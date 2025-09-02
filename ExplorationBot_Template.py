#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist, Quaternion
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from turtlesim.msg import Pose
import numpy as np
import tf
from math import pow, atan2, sqrt, pi, isinf, inf,  acos, sin, cos, asin
from enum import Enum

class ExplorationBot:

    def __init__(self):
        # Creates node
        rospy.init_node('MyExplorationBot', anonymous=True)

        # Publisher which will publish to the topic '/turtle1/cmd_vel'.
        self.velocity_publisher = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        # Subscribe to odometry and laserscans
        self.pose_subscriber = rospy.Subscriber('/odom', Odometry, self.update_odom)
        self.pose_subscriber = rospy.Subscriber('/scan', LaserScan, self.update_scan)
        self.map_subscriber = rospy.Subscriber('/map', OccupancyGrid, self.update_map)

        self.robot_radius = 0.075 #Tourtlebot3
        self.clearance   = 0.01   # zusätzliche Sicherheitszone

        self.visited_frontiers = set()

        self.rate = rospy.Rate(10)

    def update_odom(self, data):
        # Callback function which is called when a new message of type Pose is
        # received by the subscriber.
        self.odom = data

    def update_scan(self, data):
        # Callback function which is called when a new message of type Pose is
        # received by the subscriber.
        ranges = list(data.ranges)
        
        for i, r in enumerate(ranges):
            if r == 0.0: 
                ranges[i] = float('inf')
                
        data.ranges = ranges

        self.scan = data

    def update_map(self, data):
        self.map = data

        self.local_dyn = np.zeros((self.map.info.height, self.map.info.width), dtype=np.int8)

    def movement(self):
        vel_msg = Twist()

        # 1) Warte auf alle Daten
        rospy.loginfo('Waiting for odom, scan and map...')
        while not (hasattr(self, 'odom') and hasattr(self, 'scan') and hasattr(self, 'map')):
            self.rate.sleep()
        rospy.loginfo('… all data ready, starting exploration')
        rospy.loginfo('>>> ENTERING MAIN LOOP <<<')

        # 2) Exploration‐Schleife
        while not rospy.is_shutdown():
            # 2.1 Frontiers finden
            frontiers = self.find_frontiers(safety_dist=0.1)
            rospy.loginfo(f'  found {len(frontiers)} raw frontiers')
            if not frontiers:
                rospy.loginfo('No frontiers left – done.')
                break

            # Blacklist‐Filter: bereits besuchte Ziele überspringen
            frontiers = [
                (x, y) for (x, y) in frontiers
                if (round(x, 2), round(y, 2)) not in self.visited_frontiers
            ]
            rospy.loginfo(f'  after blacklist: {len(frontiers)} frontiers')
            if not frontiers:
                rospy.loginfo('All remaining frontiers have been blacklisted – done.')
                break

            # 2.2 Nach Distanz sortieren
            rx = self.odom.pose.pose.position.x
            ry = self.odom.pose.pose.position.y
            frontiers.sort(key=lambda f: sqrt((f[0] - rx)**2 + (f[1] - ry)**2))

            # 2.3 Mindestabstand filtern
            min_dist = 0.0  # Meter
            frontiers = [
                (x, y) for (x, y) in frontiers
                if sqrt((x - rx)**2 + (y - ry)**2) >= min_dist
            ]
            rospy.loginfo(f'  after min_dist filter: {len(frontiers)} frontiers')
            if not frontiers:
                rospy.loginfo(f'No frontiers beyond {min_dist} m – done.')
                break

            # 2.4 Pro Frontier: Planen & Abfahren
            for fx, fy in frontiers:
                rospy.loginfo(f'Trying frontier at ({fx:.2f}, {fy:.2f})')

                # 2.4.1 Lokale Costmap für dynamische Hindernisse aktualisieren
                self.update_local_costmap()

                start_cell = self.world_to_cell(rx, ry)
                goal_cell  = self.world_to_cell(fx, fy)

                # 2.4.2 A*-Pfad berechnen (berücksichtigt jetzt local_dyn)
                rospy.loginfo(' → calling find_path() now')
                raw_path = self.find_path(start_cell, goal_cell)
                if not raw_path:
                    rospy.logwarn('  no path, skip')
                    rospy.logwarn(f'    skipped frontier ({fx:.2f},{fy:.2f})')
                    continue

                rospy.loginfo(f'  raw_path length = {len(raw_path)}')
                # 2.4.3 Clearance-sensitive Smoothing
                path = self.smooth_path(raw_path)
                rospy.loginfo(f'  path smoothed to {len(path)} waypoints')

                # Fallback auf rohen Pfad, wenn geglätteter trivial
                if len(path) < 2:
                    rospy.logwarn('  smoothed path trivial – falling back to raw_path')
                    path = raw_path

                # 2.4.4 Pfad abfahren mit dynamischer Hinderniserkennung
                rospy.loginfo(f'  entering follow_path() with {len(path)} waypoints')
                success = self.follow_path(path)
                if not success:
                    rospy.loginfo('  dynamic or static obstacle blocked path – replanning')
                    # Taucht ein dynamisches Hindernis auf, planen wir sofort neu, ohne zu blacklisten.
                    # Position neu bestimmen und erneut A* versuchen:
                    pos = self.odom.pose.pose.position
                    new_start = self.world_to_cell(pos.x, pos.y)
                    # Aktualisiere lokale Costmap nochmal
                    self.update_local_costmap()
                    new_raw = self.find_path(new_start, goal_cell)
                    if new_raw:
                        rospy.loginfo('  replanning succeeded – smoothing new path')
                        new_path = self.smooth_path(new_raw)
                        if len(new_path) < 2:
                            new_path = new_raw
                        rospy.loginfo(f'  following replanned path with {len(new_path)} waypoints')
                        success = self.follow_path(new_path)
                    # Wenn auch der Replan scheitert, blackliste das Frontier
                    if not success:
                        rospy.logwarn('  replanned path failed – blacklisting frontier')
                        self.visited_frontiers.add((round(fx, 2), round(fy, 2)))
                        continue

                # 2.5 Erfolgreich erreicht: blacklist Ziel
                key = (round(fx, 2), round(fy, 2))
                self.visited_frontiers.add(key)
                rospy.loginfo(f'Frontier {key} reached – blacklisted')
                break
            else:
                rospy.logerr('All frontiers failed or blacklisted → exploration ends')
                break

            # 2.6 Kleiner Puffer vor nächster Iteration
            rospy.sleep(1.0)

        # 3) Endgültig anhalten
        vel_msg.linear.x  = 0.0
        vel_msg.angular.z = 0.0
        self.velocity_publisher.publish(vel_msg)
        rospy.sleep(1)


    def find_frontiers(self, safety_dist=0.15):
        """
        Scannt das OccupancyGrid self.map und gibt eine Liste von Frontier-
        Punkten (x,y in Weltkoordinaten) zurück, die:
          1) selbst freie Zellen sind (data == 0),
          2) mindestens einen unbekannten Nachbarn haben (data == -1),
          3) mindestens einen bekannten freien Nachbarn haben (data == 0),
          4) und weiter als safety_dist von jeder bekannten Wand entfernt sind.
        """
        grid = self.map
        w, h   = grid.info.width, grid.info.height
        res    = grid.info.resolution
        ox, oy = grid.info.origin.position.x, grid.info.origin.position.y
        data   = np.array(grid.data).reshape((h, w))

        # Sicherheitsradius in Zellen
        r = int(np.ceil(safety_dist / res))
        frontiers = []

        for iy in range(h):
            for ix in range(w):
                # 1) muss selbst freie Zelle sein
                if data[iy, ix] != 0:
                    continue

                # 2) prüfen auf Unknown- und freien Nachbarn
                has_unknown = False
                has_free_nb = False
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = iy + dy, ix + dx
                        if not (0 <= ny < h and 0 <= nx < w):
                            continue
                        val = data[ny, nx]
                        if val == -1:
                            has_unknown = True
                        elif val == 0:
                            has_free_nb = True
                        if has_unknown and has_free_nb:
                            break
                    if has_unknown and has_free_nb:
                        break
                if not has_unknown or not has_free_nb:
                    continue

                # 3) Sicherheitsabstand: keine bekannte Wand im Umkreis r Zellen
                window = data[max(0, iy - r):min(h, iy + r + 1),
                              max(0, ix - r):min(w, ix + r + 1)]
                if np.any(window == 100):
                    continue

                # 4) alles okay → Frontier-Zelle merken
                x = ox + (ix + 0.5) * res
                y = oy + (iy + 0.5) * res
                frontiers.append((x, y))

        return frontiers


    def choose_frontier(self, frontiers):
        """
        Wählt aus einer Liste von (x,y)-Frontiers diejenige aus,
        die den geringsten euklidischen Abstand zur aktuellen Roboter-
        Position (aus Odometry) hat.
        """
        if not frontiers:
            return None

        # Roboterposition aus Odometry
        rx = self.odom.pose.pose.position.x
        ry = self.odom.pose.pose.position.y

        # Abstände berechnen
        dists = [sqrt((x - rx)**2 + (y - ry)**2) for x, y in frontiers]
        idx = int(np.argmin(dists))
        return frontiers[idx]


    def prune_path(self, cell_path):
        """
        Entfernt alle Zwischenpunkte, deren Richtungsvektor sich nicht
        ändert, und behält nur Start, Eckpunkte und Ziel.
        cell_path: Liste von (i,j)-Tupeln
        returns: reduzierte Liste von (i,j)-Tupeln
        """
        if len(cell_path) < 3:
            return cell_path[:]

        pruned = [cell_path[0]]
        prev_dx = cell_path[1][0] - cell_path[0][0]
        prev_dy = cell_path[1][1] - cell_path[0][1]

        for k in range(1, len(cell_path)-1):
            dx = cell_path[k+1][0] - cell_path[k][0]
            dy = cell_path[k+1][1] - cell_path[k][1]
            if (dx, dy) != (prev_dx, prev_dy):
                pruned.append(cell_path[k])
                prev_dx, prev_dy = dx, dy

        pruned.append(cell_path[-1])
        return pruned

    def find_path(self, start_cell, goal_cell):
        """
        A*-Planner auf dem OccupancyGrid mit:
         - 8-Nachbarschaft, aber ohne corner-cutting
         - echte Kreis-Inflation (robot_radius + clearance)
         - Risiko-Kosten im Gürtelbereich
         - Drehstrafe bei Richtungswechsel
        Liefert die auf Eckpunkte reduzierte Zelle-Liste.
        """
        grid   = self.map
        H, W   = grid.info.height, grid.info.width
        res    = grid.info.resolution
        data   = np.array(grid.data).reshape((H, W))

        # Inflationsradien in Zellen
        r1 = int(np.ceil(self.robot_radius / res))                      # Block-Radius
        r2 = int(np.ceil((self.robot_radius + self.clearance) / res))    # Risiko-Gürtel

        Ct     = 100.0   # Kosten im Risiko-Gürtel
        C_turn =   1.0   # Strafe für Richtungswechsel

        # A*-Datenstrukturen
        open_set  = {start_cell}
        came_from = {}
        g_score   = {start_cell: 0.0}
        def h(c):
            dy = (c[0] - goal_cell[0]) * res
            dx = (c[1] - goal_cell[1]) * res
            return sqrt(dx*dx + dy*dy)
        f_score = {start_cell: h(start_cell)}

        # Bewegungsvektoren + Grundkosten
        diag = sqrt(2.0)
        moves = [
            (-1,  0, 1.0), (1,  0, 1.0),
            (0, -1, 1.0), (0,  1, 1.0),
            (-1, -1, diag), (-1, 1, diag),
            (1, -1, diag),  (1,  1, diag)
        ]

        while open_set:
            current = min(open_set, key=lambda c: f_score.get(c, inf))
            if current == goal_cell:
                # Pfad rekonstruieren und Eckpunkte filtern
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start_cell)
                return self.prune_path(path[::-1])

            open_set.remove(current)

            for di, dj, move_cost in moves:
                ni, nj = current[0] + di, current[1] + dj

                # 1) no corner-cutting: diagonaler Schritt nur wenn beide orthonormale Nachbarn frei
                if abs(di) == 1 and abs(dj) == 1:
                    if data[current[0] + di, current[1]] != 0 or data[current[0], current[1] + dj] != 0:
                        continue

                # 2) innerhalb Grid?
                if not (0 <= ni < H and 0 <= nj < W):
                    continue
                # 3) nur freie Zellen
                if data[ni, nj] != 0:
                    continue

                # 4) Zone1: unpassierbar im Block-Radius r1
                ys1, ye1 = max(0, ni - r1), min(H, ni + r1 + 1)
                xs1, xe1 = max(0, nj - r1), min(W, nj + r1 + 1)
                if np.any(data[ys1:ye1, xs1:xe1] == 100):
                    continue

                # 5) Zone2: Risiko-Gürtel r1<d≤r2?
                ys, ye = max(0, ni - r2), min(H, ni + r2 + 1)
                xs, xe = max(0, nj - r2), min(W, nj + r2 + 1)
                window = data[ys:ye, xs:xe]
                risk_cost = Ct if np.any(window == 100) else 0.0

                # 6) Drehstrafe
                turn_cost = 0.0
                if current in came_from:
                    prev = came_from[current]
                    dxp = current[0] - prev[0]
                    dyp = current[1] - prev[1]
                    if (di, dj) != (dxp, dyp):
                        turn_cost = C_turn

                # 7) g- und f-Wert aktualisieren
                g_new = g_score[current] + move_cost + risk_cost + turn_cost
                neigh = (ni, nj)
                if g_new < g_score.get(neigh, inf):
                    came_from[neigh] = current
                    g_score[neigh]   = g_new
                    f_score[neigh]   = g_new + h(neigh)
                    open_set.add(neigh)

        # kein Pfad gefunden
        return []

    def update_local_costmap(self):
        """
        Füllt self.local_dyn[i,j] = 100 für dynamische Hindernisse,
        alle anderen auf 0 setzen.
        """
        grid = self.map
        H, W = grid.info.height, grid.info.width
        data = np.array(grid.data).reshape((H, W))
        # zurücksetzen
        self.local_dyn.fill(0)
        pos = self.odom.pose.pose.position
        ori = self.odom.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion(
            [ori.x, ori.y, ori.z, ori.w]
        )
        scan = self.scan
        for idx, meas in enumerate(scan.ranges):
            if isinf(meas):
                continue
            # prüfe nur Hindernisse, die im statischen Grid noch frei/unknown sind
            ang = scan.angle_min + idx * scan.angle_increment
            obs_x = pos.x + meas * cos(yaw + ang)
            obs_y = pos.y + meas * sin(yaw + ang)
            i, j = self.world_to_cell(obs_x, obs_y)
            if 0 <= i < H and 0 <= j < W:
                val = data[i, j]
                if (val == 0 or val == -1) and meas < (self.robot_radius + self.clearance):
                    self.local_dyn[i, j] = 100

    def frontier_revealed_new_space(self, gx, gy, window=3):
        """
        Prüft im letzten OccupancyGrid, ob um (gx,gy) neue freie Zellen
        (data==0) aufgetaucht sind. Liefert True, wenn ja.
        """
        grid = self.map
        res  = grid.info.resolution
        ox, oy = grid.info.origin.position.x, grid.info.origin.position.y

        ix = int((gx - ox) / res)
        iy = int((gy - oy) / res)
        data = np.array(grid.data).reshape((grid.info.height,
                                           grid.info.width))

        ys = max(0, iy-window); ye = min(data.shape[0], iy+window+1)
        xs = max(0, ix-window); xe = min(data.shape[1], ix+window+1)
        patch = data[ys:ye, xs:xe]

        # Wenn irgendwo frei (0), gilt als "new space"
        return np.any(patch == 0)


    def world_to_cell(self, x, y):
        """Wandelt Weltkoordinaten in Grid-Indizes (i,j) um."""
        origin = self.map.info.origin.position
        res = self.map.info.resolution
        j = int((x - origin.x) / res)
        i = int((y - origin.y) / res)
        return (i, j)

    def cell_to_world(self, cell):
        """Wandelt Grid-Indizes (i,j) in Weltkoordinaten (x,y) um."""
        i, j = cell
        origin = self.map.info.origin.position
        res = self.map.info.resolution
        x = origin.x + (j + 0.5) * res
        y = origin.y + (i + 0.5) * res
        return (x, y)

    def follow_path(self, cell_path,
                    v=0.15, k_ang=2.0, max_omega=1.0,
                    pos_tolerance=0.075, ang_tolerance=0.075):
        """
        Punkt-für-Punkt Nachführung mit Pivot-Turn und permanentem Proximity- &
        Dynamic-Check. Gibt False zurück, wenn in der Dreh- oder Vorwärtsphase
        ein statisches oder dynamisches Hindernis zu nah ist.
        """
        # 1) Live-Replan, falls Startzelle verschoben
        pos = self.odom.pose.pose.position
        current_cell = self.world_to_cell(pos.x, pos.y)
        if current_cell != cell_path[0]:
            rospy.loginfo("Startposition geändert → Replan from new start")
            goal_cell = cell_path[-1]
            cell_path = self.find_path(current_cell, goal_cell)
            if not cell_path:
                rospy.logwarn("Replan gescheitert → Abbruch")
                return False

        waypoints = [self.cell_to_world(c) for c in cell_path]
        # Entferne bereits erreichte Punkte
        pos = self.odom.pose.pose.position
        waypoints = [(wx,wy) for (wx,wy) in waypoints
                     if sqrt((wx-pos.x)**2 + (wy-pos.y)**2) >= pos_tolerance]

        vel_msg = Twist()
        rate = rospy.Rate(20)

        for wx, wy in waypoints:
            # --- Pivot-Turn ---
            while not rospy.is_shutdown():
                pos = self.odom.pose.pose.position
                ori = self.odom.pose.pose.orientation
                _, _, yaw = tf.transformations.euler_from_quaternion(
                    [ori.x, ori.y, ori.z, ori.w]
                )

                dx, dy = wx - pos.x, wy - pos.y
                target_ang = atan2(dy, dx)
                ang_err = (target_ang - yaw + pi) % (2*pi) - pi
                if abs(ang_err) < ang_tolerance:
                    break

                # Kontrolliere statische Nähe
                if self.too_close():
                    rospy.logwarn("Too close to static obstacle during rotation → aborting")
                    self.recover_from_slip()
                    return False

                # Kontrolliere dynamische Hindernisse
                if self.dynamic_obstacle_detected():
                    rospy.logwarn("Dynamic obstacle detected during rotation → aborting")
                    self.recover_from_slip()
                    return False

                omega = max(-max_omega, min(max_omega, k_ang * ang_err))
                vel_msg.linear.x = 0.0
                vel_msg.angular.z = omega
                self.velocity_publisher.publish(vel_msg)
                rate.sleep()

            # --- Geradeausfahrt ---
            while not rospy.is_shutdown():
                pos = self.odom.pose.pose.position
                ori = self.odom.pose.pose.orientation
                _, _, yaw = tf.transformations.euler_from_quaternion(
                    [ori.x, ori.y, ori.z, ori.w]
                )
                dx, dy = wx - pos.x, wy - pos.y
                dist = sqrt(dx*dx + dy*dy)
                if dist < pos_tolerance:
                    break

                # Winkelkorrektur
                target_ang = atan2(dy, dx)
                ang_err = (target_ang - yaw + pi) % (2*pi) - pi
                omega = max(-max_omega, min(max_omega, k_ang * ang_err))
                vel_msg.linear.x  = v
                vel_msg.angular.z = omega
                self.velocity_publisher.publish(vel_msg)

#                # Check statische Nähe
                if self.too_close():
                    rospy.logwarn("Too close to static obstacle during forward motion → aborting")
                    self.recover_from_slip()
                    return False

                # Check dynamische Hindernisse
                if self.dynamic_obstacle_detected():
                    rospy.logwarn("Dynamic obstacle detected during forward motion → aborting")
                    self.recover_from_slip()
                    return False

                rate.sleep()

        # 3) Anhalten
        vel_msg.linear.x = 0.0
        vel_msg.angular.z = 0.0
        self.velocity_publisher.publish(vel_msg)
        rospy.sleep(1)

        # 4) Finale Zielprüfung (unchanged)
        goal_x, goal_y = waypoints[-1] if waypoints else self.cell_to_world(cell_path[-1])
        return self.goal_is_free(goal_x, goal_y, clearance=0.05)



    def goal_is_free(self, gx, gy, clearance=0.05):
        """
        Prüft anhand des letzten LaserScans in einem Winkelkegel um die Zielrichtung,
        ob das Ziel (gx,gy) frei ist. Gibt False zurück, wenn in diesem Kegel ein
        Hindernis näher liegt als das Ziel minus clearance.
        """
        # 1) Pose & Orientierung
        pos = self.odom.pose.pose.position
        ori = self.odom.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion(
            [ori.x, ori.y, ori.z, ori.w]
        )

        # 2) Vektor & Abstand zum Ziel
        dx = gx - pos.x;  dy = gy - pos.y
        dist = sqrt(dx*dx + dy*dy)
        if dist <= 0:
            return False
        ang_to_goal = atan2(dy, dx)
        # rel. Winkel in [-π,π]
        rel_ang = (ang_to_goal - yaw + pi) % (2*pi) - pi

        scan = self.scan

        # 3) Halbwinkel des Prüf-Kegels
        half_width = self.robot_radius + clearance
        delta_ang = asin(min(1.0, half_width / dist))

        #    — plus ein fester Mindestwinkel von ±20°
        min_deg = 20.0 * pi/180.0
        delta_ang = max(delta_ang, min_deg)

        # 4) Indexbereich berechnen
        i0 = int(round((rel_ang - delta_ang - scan.angle_min) 
                       / scan.angle_increment))
        i1 = int(round((rel_ang + delta_ang - scan.angle_min) 
                       / scan.angle_increment))
        i0 = max(0, min(i0, len(scan.ranges)-1))
        i1 = max(0, min(i1, len(scan.ranges)-1))

        # 5) Alle Strahlen im Kegel prüfen
        for idx in range(i0, i1+1):
            meas = scan.ranges[idx]
            if not isinf(meas) and meas + clearance < dist:
                return False

        return True

    def too_close(self, threshold=None, fov_deg=60.0):
        """
        Prüft im Front‐Field‐of‐View (±fov_deg/2 um die Robotervorderseite),
        ob irgendein LaserScan-Wert unter threshold liegt.
        threshold: Schwellenwert in Metern (default: robot_radius + clearance)
        fov_deg:    Prüf‐Winkelbreite in Grad (default: 90° → ±45°)
        """
        if threshold is None:
            threshold = self.robot_radius + self.clearance

        scan = self.scan
        idx_mid = int(round((0.0 - scan.angle_min) / scan.angle_increment))
        half_span = int(round((fov_deg * pi/180.0) 
                              / scan.angle_increment / 2.0))

        i0 = max(0,   idx_mid - half_span)
        i1 = min(len(scan.ranges) - 1, idx_mid + half_span)

        for r in scan.ranges[i0:i1+1]:
            if not isinf(r) and r < threshold:
                return True
        return False



    def recover_from_slip(self, backoff_dist=0.05):
        """
        Rückwärts aus der Gefahrenzone und leichte Drehung, 
        damit anschließend neu geplant werden kann.
        """
        rospy.loginfo("recover_from_slip(): starting backoff")
        vel = Twist()
        rate = rospy.Rate(10)

        # 1) Rückwärts fahren um backoff_dist
        start_x = self.odom.pose.pose.position.x
        start_y = self.odom.pose.pose.position.y
        moved = 0.0
        while moved < backoff_dist and not rospy.is_shutdown():
            vel.linear.x = -0.05
            vel.angular.z = 0
            self.velocity_publisher.publish(vel)
            rate.sleep()
            dx = self.odom.pose.pose.position.x - start_x
            dy = self.odom.pose.pose.position.y - start_y
            moved = sqrt(dx*dx + dy*dy)

        # 2) Leichte Zufallsdrehung (45°)
        ori = self.odom.pose.pose.orientation
        _, _, yaw0 = tf.transformations.euler_from_quaternion(
            [ori.x, ori.y, ori.z, ori.w]
        )
        target_yaw = yaw0 + pi/4
        while not rospy.is_shutdown():
            ori = self.odom.pose.pose.orientation
            _, _, yaw = tf.transformations.euler_from_quaternion(
                [ori.x, ori.y, ori.z, ori.w]
            )
            err = (target_yaw - yaw + pi) % (2*pi) - pi
            if abs(err) < 0.05:
                break
            vel.linear.x = 0
            vel.angular.z = max(-0.5, min(0.5, 2.0 * err))
            self.velocity_publisher.publish(vel)
            rate.sleep()

        # 3) Stoppen
        vel.linear.x = 0
        vel.angular.z = 0
        self.velocity_publisher.publish(vel)
        rospy.sleep(0.5)

    def line_of_sight_with_clearance(self, a, b):
        """
        Prüft, ob die direkte Verbindung von Zelle a=(ia,ja) nach b=(ib,jb)
        mit Inflationsradius r_cells frei ist.
        """
        grid = self.map
        H, W = grid.info.height, grid.info.width
        data = np.array(grid.data).reshape((H, W))
        res  = grid.info.resolution

        # Inflationsradius in Zellen
        r_cells = int(np.ceil((self.robot_radius + self.clearance) / res))

        # Bresenham zwischen a und b
        ia, ja = a; ib, jb = b
        dx = abs(jb - ja); sx = 1 if ja < jb else -1
        dy = -abs(ib - ia); sy = 1 if ia < ib else -1
        err = dx + dy

        i, j = ia, ja
        while True:
            # Prüfe Kreis um (i,j)
            ys, ye = max(0, i-r_cells), min(H, i+r_cells+1)
            xs, xe = max(0, j-r_cells), min(W, j+r_cells+1)
            for ii in range(ys, ye):
                for jj in range(xs, xe):
                    if (ii-i)**2 + (jj-j)**2 <= r_cells**2 and data[ii,jj] == 100:
                        return False

            if (i, j) == (ib, jb):
                return True

            e2 = 2*err
            if e2 >= dy:
                err += dy
                j += sx
            if e2 <= dx:
                err += dx
                i += sy

    def smooth_path(self, cell_path):
        rospy.loginfo(f"  smooth_path: input {len(cell_path)} waypoints")
        if not cell_path:
            rospy.loginfo("  smooth_path: empty input → returning []")
            return []

        smoothed = [cell_path[0]]
        i = 0
        N = len(cell_path)
        # Haupt‐Loop über die Pfadpunkte
        while i < N-1:
            j = N-1
            # Versuche, den weitesten j zu finden
            rospy.logdebug(f"    smooth: at i={i}, trying j from {N-1} down")
            while j > i:
                # Logge den Test
                rospy.logdebug(f"      testing LOS for segment {i}→{j}")
                if self.line_of_sight_with_clearance(cell_path[i], cell_path[j]):
                    rospy.logdebug(f"      segment {i}→{j} valid, selecting")
                    break
                j -= 1
            # Wenn j==i, dann konnten wir nicht weiter – zwinge nächsten Punkt
            if j == i:
                j = i + 1
                rospy.logwarn(f"      could not smooth past i={i}, forcing j={j}")
            smoothed.append(cell_path[j])
            i = j

        rospy.loginfo(f"  smooth_path: output {len(smoothed)} waypoints")
        return smoothed

    def dynamic_obstacle_detected(self, threshold=None, fov_deg=90.0):
        """
        Erkennen von dynamischen Hindernissen: 
        Prüft im Laser-Scan im Sektor ±(fov_deg/2)°, ob ein Messpunkt
        innerhalb (robot_radius + clearance) liegt UND in der statischen Karte
        an dieser Position kein bekanntes Hindernis (100) steht.
        """

        if threshold is None:
            threshold = self.robot_radius + self.clearance

        scan = self.scan
        # Index der frontalen Richtung (Winkel 0)
        idx_mid = int(round((0.0 - scan.angle_min) / scan.angle_increment))
        # Wieviele Strahlen die ±fov abdecken
        half_span = int(round((fov_deg * pi/180.0) 
                              / scan.angle_increment / 2.0))
        i0 = max(0, idx_mid - half_span)
        i1 = min(len(scan.ranges) - 1, idx_mid + half_span)

        # Roboterpose und -ausrichtung
        pos = self.odom.pose.pose.position
        ori = self.odom.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion(
            [ori.x, ori.y, ori.z, ori.w]
        )

        # Statisches Karten-Raster
        grid = self.map
        H, W = grid.info.height, grid.info.width
        data = np.array(grid.data).reshape((H, W))
        res = grid.info.resolution
        ox = grid.info.origin.position.x
        oy = grid.info.origin.position.y

        # Durchlaufe alle Laser-Strahlen im relevanten Winkelbereich
        for idx in range(i0, i1+1):
            meas = scan.ranges[idx]
            if isinf(meas):
                continue
            # Wenn Messung größer als unser Threshold, uninteressant
            if meas > threshold:
                continue

            # Winkel der Strahlt in Welt-Rahmen
            ang = scan.angle_min + idx * scan.angle_increment
            # berechne Welt-Koordinaten des gemessenen Punktes
            obs_x = pos.x + meas * cos(yaw + ang)
            obs_y = pos.y + meas * sin(yaw + ang)

            # Karte-Index der gemessenen Position
            j = int((obs_x - ox) / res)
            i = int((obs_y - oy) / res)

            if 0 <= i < H and 0 <= j < W:
                val = data[i, j]
                # Wenn statische Karte an dieser Zelle frei (0) oder unbekannt (-1),
                # aber das Messergebnis näher ist als threshold, dann dynamisch
                if val == 0 or val == -1:
                    rospy.logwarn(f"  Dynamic obstacle at cell ({i},{j}), "
                                  f"meas={meas:.2f} < threshold={threshold:.2f}")
                    return True

        return False


if __name__ == '__main__':
    try:
        x = ExplorationBot()
        x.movement()
    except rospy.ROSInterruptException:
        pass
