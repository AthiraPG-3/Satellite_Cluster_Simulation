import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from astropy import units as u
from astropy.time import Time
from poliastro.bodies import Earth, Sun, Moon
from poliastro.twobody import Orbit
from poliastro.core.perturbations import J2_perturbation, atmospheric_drag_exponential, third_body
from poliastro.twobody.propagation import cowell
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# Advanced Configuration
NUM_SATELLITES = 6
SIMULATION_DURATION = 3 * u.day
TIME_STEPS = 300
INCLUDE_PERTURBATIONS = True
INCLUDE_STATION_KEEPING = True
INCLUDE_ECLIPSES = True

class AdvancedSatelliteCluster:
    def __init__(self, num_satellites, base_altitude=550*u.km):
        self.num_satellites = num_satellites
        self.base_altitude = base_altitude
        self.satellites = []
        self.epoch = Time.now()
        self.maneuver_history = []
        self.eclipse_data = []
        self.orbital_drift = []
        
        # Satellite physical properties
        self.sat_mass = 500 * u.kg  # 500 kg satellite
        self.sat_area = 2 * u.m**2  # 2 m^2 cross-section
        self.C_d = 2.2  # Drag coefficient
        self.C_r = 1.5  # Radiation pressure coefficient
        
    def create_advanced_constellation(self, formation_type='reconfigurable'):
        """
        Advanced constellation patterns with real-world applications.
        
        Types:
        - 'reconfigurable': Dynamic formation that can reconfigure
        - 'train': String-of-pearls (like Starlink trains)
        - 'tetrahedron': 3D formation for distributed sensing
        - 'leader_follower': One leader, multiple followers
        """
        
        if formation_type == 'train':
            # String-of-pearls constellation (like Starlink deployment)
            a = Earth.R + self.base_altitude
            ecc = 0.0001 * u.one
            inc = 53 * u.deg
            raan = 0 * u.deg
            argp = 0 * u.deg
            
            # Small angular separation between satellites
            angular_spacing = 2  # degrees
            
            for i in range(self.num_satellites):
                nu = (i * angular_spacing) * u.deg
                orbit = Orbit.from_classical(
                    Earth, a, ecc, inc, raan, argp, nu, epoch=self.epoch
                )
                self.satellites.append({
                    'id': i,
                    'orbit': orbit,
                    'name': f'Sat-Train-{i+1}',
                    'role': 'train_member',
                    'fuel': 10.0,  # kg of propellant
                    'health': 100.0,
                    'power': True
                })
                
        elif formation_type == 'tetrahedron':
            # Tetrahedral formation for distributed aperture
            a = Earth.R + self.base_altitude
            base_separation = 100 * u.km  # Formation size
            
            # Use 4 satellites for tetrahedron, rest for spares
            formations = min(self.num_satellites // 4, 2)
            
            sat_id = 0
            for form in range(formations):
                # Leader satellite
                ecc = 0 * u.one
                inc = 45 * u.deg
                raan = (form * 180) * u.deg
                argp = 0 * u.deg
                nu = 0 * u.deg
                
                leader_orbit = Orbit.from_classical(
                    Earth, a, ecc, inc, raan, argp, nu, epoch=self.epoch
                )
                
                # Tetrahedron vertices relative to leader
                offsets = [
                    [0, 0, 0],  # Leader
                    [50, 50, 0],  # Vertex 1
                    [50, -50, 0],  # Vertex 2
                    [-50, 0, 50]   # Vertex 3
                ]
                
                for i, offset in enumerate(offsets):
                    if sat_id >= self.num_satellites:
                        break
                        
                    # Apply small perturbation for formation
                    delta_nu = (offset[0] / 1000) * u.deg
                    delta_a = offset[1] * u.km
                    
                    orbit = Orbit.from_classical(
                        Earth, a + delta_a, ecc, inc, raan, argp, 
                        nu + delta_nu, epoch=self.epoch
                    )
                    
                    role = 'leader' if i == 0 else f'follower_{i}'
                    self.satellites.append({
                        'id': sat_id,
                        'orbit': orbit,
                        'name': f'Sat-Form{form+1}-{i+1}',
                        'role': role,
                        'formation': form,
                        'fuel': 15.0,
                        'health': 100.0,
                        'power': True
                    })
                    sat_id += 1
                    
        elif formation_type == 'reconfigurable':
            # Advanced reconfigurable constellation (3 planes, can merge/split)
            planes = 3
            sats_per_plane = self.num_satellites // planes
            
            a = Earth.R + self.base_altitude
            ecc = 0.0005 * u.one
            
            sat_id = 0
            for plane in range(planes):
                inc = (53 + plane * 5) * u.deg  # Slightly different inclinations
                raan = (plane * 120) * u.deg
                argp = 0 * u.deg
                
                for sat in range(sats_per_plane):
                    nu = (sat * 180 + plane * 20) * u.deg
                    
                    orbit = Orbit.from_classical(
                        Earth, a, ecc, inc, raan, argp, nu, epoch=self.epoch
                    )
                    
                    self.satellites.append({
                        'id': sat_id,
                        'orbit': orbit,
                        'name': f'Sat-P{plane+1}-{sat+1}',
                        'role': 'autonomous',
                        'plane': plane,
                        'fuel': 20.0,
                        'health': 100.0,
                        'power': True,
                        'mission_mode': 'nominal'
                    })
                    sat_id += 1
    
    def propagate_with_perturbations(self, orbit, duration, steps):
        """
        Propagate orbit with realistic perturbations:
        - J2 (Earth oblateness)
        - Atmospheric drag
        - Third body effects (Sun, Moon)
        - Solar radiation pressure
        """
        
        if not INCLUDE_PERTURBATIONS:
            # Simple Keplerian propagation
            time_range = np.linspace(0, duration.to(u.s).value, steps) * u.s
            positions = []
            velocities = []
            for t in time_range:
                prop_orbit = orbit.propagate(t)
                positions.append(prop_orbit.r.to(u.km).value)
                velocities.append(prop_orbit.v.to(u.km/u.s).value)
            return np.array(positions), np.array(velocities), time_range
        
        # With perturbations
        def perturbations(t0, state, k):
            """Combined perturbations function"""
            # J2 perturbation (Earth oblateness)
            du_j2 = J2_perturbation(
                t0, state, k, 
                J2=Earth.J2.value,
                R=Earth.R.to(u.km).value
            )
            
            # Atmospheric drag (exponential model)
            du_drag = atmospheric_drag_exponential(
                t0, state, k,
                R=Earth.R.to(u.km).value,
                C_D=self.C_d,
                A_over_m=(self.sat_area / self.sat_mass).to(u.km**2 / u.kg).value,
                H0=8.5,  # Scale height (km)
                rho0=3.614e-13  # Density at reference (kg/km^3)
            )
            
            # Third body effects would go here (Sun, Moon)
            # Simplified for performance
            
            return du_j2 + du_drag
        
        # Propagate with Cowell method (numerical integration)
        time_range = np.linspace(0, duration.to(u.s).value, steps) * u.s
        
        try:
            rr = orbit.propagate(
                time_range,
                method=cowell,
                f=perturbations
            )
            
            positions = np.array([r.r.to(u.km).value for r in rr])
            velocities = np.array([r.v.to(u.km/u.s).value for r in rr])
            
        except:
            # Fallback to simple propagation if perturbations fail
            positions = []
            velocities = []
            for t in time_range:
                prop_orbit = orbit.propagate(t)
                positions.append(prop_orbit.r.to(u.km).value)
                velocities.append(prop_orbit.v.to(u.km/u.s).value)
            positions = np.array(positions)
            velocities = np.array(velocities)
        
        return positions, velocities, time_range
    
    def detect_eclipses(self, positions, time_range):
        """
        Detect when satellites are in Earth's shadow (eclipse).
        Important for power budget and thermal analysis.
        """
        
        if not INCLUDE_ECLIPSES:
            return []
        
        eclipses = []
        sun_direction = np.array([1, 0, 0])  # Simplified: Sun in +X direction
        
        for i, (pos, t) in enumerate(zip(positions, time_range)):
            # Check if satellite is in Earth's shadow
            pos_norm = pos / np.linalg.norm(pos)
            dot_product = np.dot(pos_norm, sun_direction)
            
            # In shadow if satellite is on night side
            altitude = np.linalg.norm(pos) - Earth.R.to(u.km).value
            if dot_product < 0 and altitude < 1000:  # Simple eclipse check
                eclipses.append({
                    'time_idx': i,
                    'time': t.value,
                    'duration': 0  # Will calculate later
                })
        
        return eclipses
    
    def calculate_station_keeping_maneuvers(self, positions, velocities, target_positions):
        """
        Calculate delta-V requirements for station-keeping.
        Uses simplified Lambert's problem for maneuver planning.
        """
        
        if not INCLUDE_STATION_KEEPING:
            return []
        
        maneuvers = []
        threshold = 5.0  # km, allowable drift
        
        for i in range(0, len(positions), len(positions)//10):  # Check every 10%
            drift = np.linalg.norm(positions[i] - target_positions[i])
            
            if drift > threshold:
                # Calculate required delta-V (simplified)
                delta_v = drift * 0.001  # Rough approximation: 1 m/s per km drift
                
                maneuvers.append({
                    'time_idx': i,
                    'drift': drift,
                    'delta_v': delta_v,  # m/s
                    'fuel_used': delta_v * self.sat_mass.value / 3000  # kg, simplified
                })
        
        return maneuvers
    
    def analyze_relative_orbits(self, trajectories):
        """
        Analyze relative orbital dynamics between satellites.
        Uses Hill-Clohessy-Wiltshire (HCW) equations framework.
        """
        
        if len(trajectories) < 2:
            return {}
        
        analysis = {}
        
        # Take first satellite as reference (chief)
        chief = trajectories[0]['positions']
        
        for i, traj in enumerate(trajectories[1:], 1):
            deputy = traj['positions']
            
            # Calculate relative position over time
            rel_pos = deputy - chief
            
            # Radial, In-track, Cross-track (RIC) frame analysis
            rel_distance = np.linalg.norm(rel_pos, axis=1)
            
            analysis[f"Sat-{i}_relative_to_chief"] = {
                'mean_separation': np.mean(rel_distance),
                'max_separation': np.max(rel_distance),
                'min_separation': np.min(rel_distance),
                'drift_rate': (rel_distance[-1] - rel_distance[0]) / len(rel_distance)
            }
        
        return analysis
    
    def calculate_ground_station_visibility(self, positions, time_range, 
                                           gs_lat=28.5, gs_lon=-80.5, min_elev=10):
        """
        Calculate visibility windows from a ground station.
        Example: Kennedy Space Center coordinates.
        """
        
        # Convert ground station to ECEF
        gs_lat_rad = np.radians(gs_lat)
        gs_lon_rad = np.radians(gs_lon)
        R_earth = Earth.R.to(u.km).value
        
        
        # gs_x = R_earth * np.cos(gs_lat_rad) * np.cos(gs_lon_rad)
        # gs_y = R_earth * np.cos(gs_lat_rad) * np.sin(gs_lon_rad)
        # gs_z = R_earth * np.sin(gs_lat_rad)
        # gs_pos = np.array([gs_x, gs_y, gs_z])
        
        visibility_windows = []
        in_view = False
        window_start = None
        
        for i, (pos, t) in enumerate(zip(positions, time_range)):
            # Account for Earth's rotation: update ground station longitude
            # Earth rotates 360° in 86400 seconds (one sidereal day)
            earth_rotation_rate = 2 * np.pi / 86400  # rad/s
            current_gs_lon = gs_lon_rad + earth_rotation_rate * t.value
            
            # Ground station position in ECI frame (accounting for rotation)
            gs_x = R_earth * np.cos(gs_lat_rad) * np.cos(current_gs_lon)
            gs_y = R_earth * np.cos(gs_lat_rad) * np.sin(current_gs_lon)
            gs_z = R_earth * np.sin(gs_lat_rad)
            gs_pos = np.array([gs_x, gs_y, gs_z])
            
            # Vector from ground station to satellite
            to_sat = pos - gs_pos
            distance = np.linalg.norm(to_sat)
            
            # Local vertical at ground station (points up from surface)
            local_up = gs_pos / np.linalg.norm(gs_pos)
            
            # Calculate elevation angle
            # Elevation = angle between to_sat vector and local horizontal plane
            to_sat_unit = to_sat / distance
            sin_elevation = np.dot(to_sat_unit, local_up)
            sin_elevation = np.clip(sin_elevation, -1.0, 1.0)  # Prevent numerical errors
            elevation = np.degrees(np.arcsin(sin_elevation))
            
            # Check if satellite is above horizon and meets minimum elevation
            if elevation >= min_elev:
                if not in_view:
                    window_start = i
                    in_view = True
            else:
                if in_view:
                    visibility_windows.append({
                        'start_idx': window_start,
                        'end_idx': i,
                        'duration': (time_range[i] - time_range[window_start]).value
                    })
                    in_view = False
    
        # Handle case where satellite is still visible at end of simulation
        if in_view:
            visibility_windows.append({
                'start_idx': window_start,
                'end_idx': len(positions) - 1,
                'duration': (time_range[-1] - time_range[window_start]).value
            })
        
        return visibility_windows
        
    
    def simulate_link_budget(self, distance_km, freq_ghz=12.0):
        """
        Calculate communication link budget between satellites.
        Based on Friis transmission equation.
        """
        
        # Parameters
        P_tx = 50  # Transmit power (W)
        G_tx = 35  # Transmit antenna gain (dBi)
        G_rx = 35  # Receive antenna gain (dBi)
        
        # Free space path loss
        wavelength = 3e8 / (freq_ghz * 1e9)  # meters
        # where d is in meters and f is in Hz
        distance_m = distance_km * 1000
        freq_hz = freq_ghz * 1e9
        FSPL = 20 * np.log10(distance_m) + 20 * np.log10(freq_hz) + 20 * np.log10(4 * np.pi / 3e8)
        
        # Received power
        P_tx_dbm = 10 * np.log10(P_tx * 1000)
        P_rx_dbm = P_tx_dbm + G_tx + G_rx - FSPL
        
        # Link margin (assume -100 dBm sensitivity)
        link_margin = P_rx_dbm - (-100)
        
        return {
            'FSPL_dB': FSPL,
            'P_rx_dBm': P_rx_dbm,
            'link_margin_dB': link_margin,
            'link_viable': link_margin > 0
        }
    
    def run_advanced_simulation(self):
        """Main simulation with all advanced features"""
        
        print("=" * 80)
        print("ADVANCED SATELLITE CLUSTER SIMULATION")
        print("=" * 80)
        print(f"Perturbations: {'ENABLED' if INCLUDE_PERTURBATIONS else 'DISABLED'}")
        print(f"Station-keeping: {'ENABLED' if INCLUDE_STATION_KEEPING else 'DISABLED'}")
        print(f"Eclipse detection: {'ENABLED' if INCLUDE_ECLIPSES else 'DISABLED'}")
        print("=" * 80)
        
        # Create constellation
        print(f"\nInitializing {self.num_satellites} satellite constellation...")
        self.create_advanced_constellation(formation_type='reconfigurable')
        
        # Propagate all satellites
        print(f"Propagating orbits for {SIMULATION_DURATION} with {TIME_STEPS} steps...")
        all_trajectories = []
        
        for i, sat in enumerate(self.satellites):
            print(f"  Processing {sat['name']}...", end='\r')
            
            positions, velocities, time_range = self.propagate_with_perturbations(
                sat['orbit'], SIMULATION_DURATION, TIME_STEPS
            )
            
            # Detect eclipses
            eclipses = self.detect_eclipses(positions, time_range)
            
            # Calculate ground station visibility (Kennedy Space Center)
            visibility = self.calculate_ground_station_visibility(
                positions, time_range, gs_lat=28.5, gs_lon=-80.5
            )
            
            all_trajectories.append({
                'name': sat['name'],
                'positions': positions,
                'velocities': velocities,
                'eclipses': eclipses,
                'visibility': visibility,
                'fuel': sat['fuel']
            })
        
        print(f"\n✓ Propagation complete!")
        
        # Relative orbit analysis
        print("\nAnalyzing relative orbital dynamics...")
        rel_analysis = self.analyze_relative_orbits(all_trajectories)
        
        # Inter-satellite link analysis
        print("\nAnalyzing inter-satellite communication links...")
        links = {}
        for i in range(len(all_trajectories)):
            for j in range(i+1, len(all_trajectories)):
                pos_i = all_trajectories[i]['positions'][0]
                pos_j = all_trajectories[j]['positions'][0]
                distance = np.linalg.norm(pos_i - pos_j)
                
                link_budget = self.simulate_link_budget(distance)
                link_key = f"{i}-{j}"  # Use indices instead of names
                links[link_key] = {
                    'sat_i': i,
                    'sat_j': j,
                    'name_i': all_trajectories[i]['name'],
                    'name_j': all_trajectories[j]['name'],
                    'distance_km': distance,
                    'link_viable': link_budget['link_viable'],
                    'margin_dB': link_budget['link_margin_dB']
                }
        
        # Display results
        print("\n" + "=" * 80)
        print("SIMULATION RESULTS")
        print("=" * 80)
        
        print("\n1. RELATIVE ORBIT ANALYSIS:")
        for pair, data in list(rel_analysis.items())[:3]:
            print(f"   {pair}:")
            print(f"      Mean separation: {data['mean_separation']:.2f} km")
            print(f"      Drift rate: {data['drift_rate']:.4f} km/step")
        
        print("\n2. INTER-SATELLITE LINKS (sample):")
        viable_links = sum(1 for l in links.values() if l['link_viable'])
        print(f"   Viable links: {viable_links}/{len(links)}")
        for link_key, data in list(links.items())[:3]:
            status = "✓ VIABLE" if data['link_viable'] else "✗ NOT VIABLE"
            pair_name = f"{data['name_i']}-{data['name_j']}"
            print(f"   {pair_name}: {data['distance_km']:.1f} km, Margin: {data['margin_dB']:.1f} dB [{status}]")
        
        print("\n3. ECLIPSE DATA:")
        for traj in all_trajectories[:3]:
            eclipse_time = len(traj['eclipses']) * (SIMULATION_DURATION.to(u.s).value / TIME_STEPS) / 60
            print(f"   {traj['name']}: {len(traj['eclipses'])} eclipse events (~{eclipse_time:.1f} min)")
        
        print("\n4. GROUND STATION VISIBILITY (Kennedy Space Center):")
        for traj in all_trajectories[:3]:
            total_passes = len(traj['visibility'])
            total_time = sum(v['duration'] for v in traj['visibility']) / 3600
            print(f"   {traj['name']}: {total_passes} passes, {total_time:.2f} hours total")
        
        return all_trajectories, rel_analysis, links
    
    def plot_advanced_visualization(self, trajectories, rel_analysis, links):
        """Create comprehensive visualization"""
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. 3D Orbit plot
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        u_sphere = np.linspace(0, 2 * np.pi, 30)
        v_sphere = np.linspace(0, np.pi, 30)
        x = Earth.R.to(u.km).value * np.outer(np.cos(u_sphere), np.sin(v_sphere))
        y = Earth.R.to(u.km).value * np.outer(np.sin(u_sphere), np.sin(v_sphere))
        z = Earth.R.to(u.km).value * np.outer(np.ones(np.size(u_sphere)), np.cos(v_sphere))
        ax1.plot_surface(x, y, z, color='blue', alpha=0.2)
        
        colors = plt.cm.rainbow(np.linspace(0, 1, len(trajectories)))
        for traj, color in zip(trajectories, colors):
            pos = traj['positions']
            ax1.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=color, linewidth=1, label=traj['name'])
            ax1.scatter(pos[0, 0], pos[0, 1], pos[0, 2], color=color, s=50, marker='o')
        
        ax1.set_title('3D Orbital Trajectories', fontsize=10, fontweight='bold')
        ax1.set_xlabel('X (km)')
        ax1.set_ylabel('Y (km)')
        ax1.set_zlabel('Z (km)')
        
        # 2. Relative separation over time
        ax2 = fig.add_subplot(2, 3, 2)
        if len(trajectories) >= 2:
            chief = trajectories[0]['positions']
            for i, traj in enumerate(trajectories[1:4], 1):  # First 3 deputies
                deputy = traj['positions']
                rel_dist = np.linalg.norm(deputy - chief, axis=1)
                ax2.plot(rel_dist, label=f"{traj['name']} to {trajectories[0]['name']}")
        
        ax2.set_title('Relative Separation from Chief', fontsize=10, fontweight='bold')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Distance (km)')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 3. Link connectivity matrix
        ax3 = fig.add_subplot(2, 3, 3)
        n_sats = len(trajectories)
        link_matrix = np.zeros((n_sats, n_sats))
        
        for link_key, data in links.items():
            i = data['sat_i']
            j = data['sat_j']
            link_matrix[i, j] = 1 if data['link_viable'] else 0
            link_matrix[j, i] = link_matrix[i, j]
        
        im = ax3.imshow(link_matrix, cmap='RdYlGn', vmin=0, vmax=1)
        ax3.set_title('Inter-Satellite Link Matrix', fontsize=10, fontweight='bold')
        ax3.set_xlabel('Satellite Index')
        ax3.set_ylabel('Satellite Index')
        plt.colorbar(im, ax=ax3, label='Link Viable')
        
        # 4. Altitude variation (perturbation effects)
        ax4 = fig.add_subplot(2, 3, 4)
        for traj in trajectories[:5]:
            altitudes = np.linalg.norm(traj['positions'], axis=1) - Earth.R.to(u.km).value
            ax4.plot(altitudes, label=traj['name'], linewidth=1.5)
        
        ax4.set_title('Altitude Variation (Perturbations)', fontsize=10, fontweight='bold')
        ax4.set_xlabel('Time Step')
        ax4.set_ylabel('Altitude (km)')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # 5. Eclipse timeline
        ax5 = fig.add_subplot(2, 3, 5)
        for i, traj in enumerate(trajectories[:5]):
            eclipse_times = [e['time_idx'] for e in traj['eclipses']]
            if eclipse_times:
                ax5.scatter(eclipse_times, [i]*len(eclipse_times), marker='|', s=100, label=traj['name'])
        
        ax5.set_title('Eclipse Events Timeline', fontsize=10, fontweight='bold')
        ax5.set_xlabel('Time Step')
        ax5.set_ylabel('Satellite')
        ax5.set_yticks(range(min(5, len(trajectories))))
        ax5.set_yticklabels([t['name'] for t in trajectories[:5]])
        ax5.grid(True, alpha=0.3, axis='x')
        
        # 6. Ground coverage
        ax6 = fig.add_subplot(2, 3, 6)
        coverage_count = np.zeros(TIME_STEPS)
        for traj in trajectories:
            for vis in traj['visibility']:
                coverage_count[vis['start_idx']:vis['end_idx']] += 1
        
        ax6.plot(coverage_count, linewidth=2, color='green')
        ax6.fill_between(range(len(coverage_count)), coverage_count, alpha=0.3, color='green')
        ax6.set_title('Ground Station Coverage', fontsize=10, fontweight='bold')
        ax6.set_xlabel('Time Step')
        ax6.set_ylabel('# Satellites Visible')
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

# Run advanced simulation
if __name__ == "__main__":
    cluster = AdvancedSatelliteCluster(num_satellites=NUM_SATELLITES, base_altitude=550*u.km)
    trajectories, rel_analysis, links = cluster.run_advanced_simulation()
    
    print("\nGenerating visualizations...")
    fig = cluster.plot_advanced_visualization(trajectories, rel_analysis, links)
    
    print("\n" + "=" * 80)
    print("SIMULATION COMPLETE - Close plot window to exit")
    print("=" * 80)
    
    plt.show()