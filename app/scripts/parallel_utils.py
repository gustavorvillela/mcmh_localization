from numba import njit, prange
import numpy as np

@njit(cache=True)
def raycast(pose, angle,max_range, limits, resolution, grid_map, grid_width, grid_height):
  """Raycasting to find obstacles."""
  x, y = pose[0], pose[1]
  dx = np.cos(angle)
  dy = np.sin(angle)
  step_size = 0.1
  max_steps = int(max_range / step_size)

  for i in range(1, max_steps + 1):
      current_x = x + i * step_size * dx
      current_y = y + i * step_size * dy

    # Convert to grid coordinates
      grid_x = int((current_x - limits[0]) / resolution)
      grid_y = int((current_y - limits[2]) / resolution)

    # Check limits
      if not (0 <= grid_x < grid_width and 0 <= grid_y < grid_height):
          return max_range

    # Check occupancy
      if grid_map[grid_y, grid_x] > 0.5:
          return i * step_size

  return max_range

@njit(cache=True)
def gaussian_prob(diff, sigma):
    return np.exp(-0.5 * (diff / sigma)**2)/np.sqrt(2*np.pi*sigma**2)


@njit(cache=True)
def p_hit(z, z_expected, sigma_hit, max_range):
    """Probability of hit - correct measurement."""
    if 0 <= z <= max_range:
        return (1 / (np.sqrt(2*np.pi) * sigma_hit)) * np.exp(-0.5 * ((z - z_expected) / sigma_hit)**2)
    return 0.0

@njit(cache=True)
def p_short(z, z_expected, lambda_short):
    """Probability of short - obstacle closer than expected."""
    if 0 <= z <= z_expected:
        return lambda_short * np.exp(-lambda_short * z)
    return 0.0

@njit(cache=True)
def p_max(z, max_range):
    """Probability of max - sensor returning maximum value."""
    return 1.0 if abs(z - max_range) < 0.001 else 0.0

@njit(cache=True)
def p_rand(z, max_range):
    """Probability of rand - random measurement."""
    return 1.0 / max_range if 0 <= z <= max_range else 0.0



@njit(cache=True)
def normalize_angle(theta):
    """
    Normalize angle to the range [-pi, pi].
    """
    return (theta + np.pi) % (2 * np.pi) - np.pi

@njit(cache=True, parallel=True)
def normalize_angle_array(angles, mean_angle):
    """
    Normalize an array of angles relative to the mean angle.
    Args:
        angles: (N,) array of angles
        mean_angle: float, mean angle
    Returns:
        (N,) array of normalized angles
    """
    n = angles.shape[0]
    result = np.empty(n, dtype=np.float32)
    for i in prange(n):
        result[i] = normalize_angle(angles[i] - mean_angle)
    return result

@njit(cache=True, parallel=True)
def compute_likelihoods(scan_ranges, angles, particles, distance_map,
                        map_resolution, map_origin, width, height,
                        sigma_hit=0.35, z_hit=0.9, z_rand=0.1, max_range=10, step=1,
                        z_short=0.05, z_max=0.05, lambda_short=0.1,
                        laser_x=0.0, laser_y=0.0, laser_yaw=0.0):
    # particles are robot base poses (base_footprint). laser_x/y/yaw is the
    # pose of the scan frame in that base frame: beams start at the sensor,
    # not at the robot centre (TurtleBot3 waffle: base_scan at x = -0.064 m).

    N = particles.shape[0]
    scores = np.zeros(N, dtype=np.float32)

    # Constant beam count: identical for every particle, so dividing by it
    # is pure numerical scaling (prevents exp underflow) and does NOT let a
    # pose improve its average by having beams skipped. Every skipped beam
    # still lands in the numerator as a random-floor penalty.
    total_beams = len(range(0, len(scan_ranges), step))
    if total_beams == 0:
        total_beams = 1  # guard against empty scan

    rand_logp = np.log(z_rand / max_range + 1e-10)      # per-beam random floor
    worst_case = rand_logp*total_beams                              # all beams random -> this average

    for i in prange(N):
        x, y, theta = particles[i]

        # Sensor pose in the map for this particle
        c_t = np.cos(theta)
        s_t = np.sin(theta)
        sx = x + c_t * laser_x - s_t * laser_y
        sy = y + s_t * laser_x + c_t * laser_y

        cos_table = np.cos(theta + laser_yaw + angles)
        sin_table = np.sin(theta + laser_yaw + angles)

        # Robot body cell (collision check stays on the robot base, not the sensor)
        mx_r = int((x - map_origin[0]) / map_resolution)
        my_r = int((y - map_origin[1]) / map_resolution)

        # 1. BODY CHECK: outside map -> reject
        if mx_r < 0 or mx_r >= width or my_r < 0 or my_r >= height:
            scores[i] = worst_case
            continue

        # Robot inside/too close to a wall -> reject
        robot_radius = 0.18
        idx_r = my_r * width + mx_r
        if distance_map[idx_r] <= robot_radius / 2:
            scores[i] = worst_case
            continue

        log_score = 0.0

        for j in range(0, len(scan_ranges), step):
            r = scan_ranges[j]

            # Invalid or max-range reading: this beam is unexplained by the
            # map at this pose -> random floor, and it STILL counts (no skip
            # of the denominator, because the denominator is now constant).
            if not np.isfinite(r) or r >= max_range or r <= 0:
                log_score += rand_logp
                continue

            lx = sx + r * cos_table[j]
            ly = sy + r * sin_table[j]
            mx = int((lx - map_origin[0]) / map_resolution)
            my = int((ly - map_origin[1]) / map_resolution)

            # Endpoint outside map -> evidence against pose -> random floor.
            if mx < 0 or mx >= width or my < 0 or my >= height:
                log_score += rand_logp
                continue

            # Likelihood-field score: dist to nearest obstacle at endpoint.
            dist = distance_map[my * width + mx]
            p_hit = gaussian_prob(dist, sigma_hit)

            p = z_hit * p_hit + z_rand * (1.0 / max_range)
            log_score += np.log(p + 1e-10)

        # Divide by the CONSTANT beam count: keeps exp() in range AND makes
        # skipped/penalized beams genuinely lower the average.
        scores[i] = log_score / total_beams

    return scores

@njit(cache=True, parallel=True)
def compute_likelihoods_raycast(scan_ranges, angles, particles, grid_map, map_resolution, limits):
    """
    Compute particle likelihoods using beam model with raycasting.
    """
    N = particles.shape[0]
    scores = np.zeros(N, dtype=np.float32)

    sigma_hit = 0.05
    z_hit = 0.8
    z_rand = 0.1
    max_range = 10.0

    grid_height, grid_width = grid_map.shape

    for i in prange(N):
        x, y, theta = particles[i]
        log_score = 0.0
        valid_count = 0

        for j in range(len(scan_ranges)):
            r_meas = scan_ranges[j]
            if np.isfinite(r_meas) and r_meas < max_range:
                valid_count += 1

                # Predicted range via raycasting
                r_pred = raycast(
                    np.array([x, y]),
                    theta + angles[j],
                    max_range,
                    limits,
                    map_resolution,
                    grid_map,
                    grid_width,
                    grid_height
                )


                # Probability from Gaussian model
                prob_hit = p_hit(r_meas, r_pred, sigma_hit, max_range)
                prob_rand = p_rand(r_meas, max_range)
                p = z_hit * prob_hit + z_rand * prob_rand
                p = max(p, 1e-6)
                log_score += np.log(p)

        if valid_count > 0:
            scores[i] = log_score #/ valid_count
        else:
            scores[i] = -np.inf

    return scores


#=======================================================================
# Metropolis-Hastings
#=======================================================================

@njit(cache=True, parallel=True)
def mh_resampling(particles, proposed_particles, likelihoods, old_weights):

    """
    Metropolis-Hastings resampling step.
    Args:
        particles: (N, 3) array of current particle poses
        proposed_particles: (N, 3) array of proposed particle poses
        likelihoods: (N,) array of likelihoods for proposed particles
        old_weights: (N,) array of weights for current particles
    Returns:
        new_particles: (N, 3) array of resampled particle poses
        new_weights: (N,) array of updated weights
    """

    N = particles.shape[0]
    new_particles = particles.copy()
    new_weights = old_weights.copy()
    log_dist_pre = np.log(old_weights + 1e-10)
    log_dist_post = np.log(likelihoods + 1e-10)

    alpha_array = np.empty(N, dtype=np.float64)

    for i in prange(N):
        p_old = old_weights[i] + 1e-10
        p_new = likelihoods[i] 
        alpha = min(1.0, p_new/p_old) 
        alpha_array[i] = alpha
        if np.random.rand() < alpha:
            new_particles[i] = proposed_particles[i]
            new_weights[i] = p_new

    acc_rate = np.mean(alpha_array)
    #print("MH acceptance rate:", acc_rate)
    return new_particles, new_weights, acc_rate


@njit(cache=True, parallel=True)
def accumulate_meta_particles(
    mh_particles,
    mh_weights,
    meta_xy,
    meta_cos,
    meta_sin,
    meta_weights
):

    N = mh_particles.shape[0]

    for i in prange(N):

        w = mh_weights[i]

        meta_weights[i] += w

        meta_xy[i, 0] += w * mh_particles[i, 0]
        meta_xy[i, 1] += w * mh_particles[i, 1]

        theta = mh_particles[i, 2]

        meta_cos[i] += w * np.cos(theta)
        meta_sin[i] += w * np.sin(theta)

@njit(cache=True, parallel=True)
def finalize_meta_particles(
    meta_xy,
    meta_cos,
    meta_sin,
    meta_weights
):

    N = meta_weights.shape[0]

    particles = np.empty((N, 3), dtype=np.float32)

    for i in prange(N):

        w = meta_weights[i]

        if w <= 1e-9:
            w = 1.0

        particles[i, 0] = meta_xy[i, 0] / w
        particles[i, 1] = meta_xy[i, 1] / w

        particles[i, 2] = np.arctan2(
            meta_sin[i],
            meta_cos[i]
        )

    return particles

@njit(cache=True, parallel=True)
def assym_mh_resampling(particles, proposed_particles, likelihoods, old_weights, trans_forward, trans_backward):

    """
    Asymmetric Metropolis-Hastings resampling step.
    Args:
        particles: (N, 3) array of current particle poses
        proposed_particles: (N, 3) array of proposed particle poses
        likelihoods: (N,) array of likelihoods for proposed particles
        old_weights: (N,) array of weights for current particles
        trans_forward: (N,) array of transition probabilities p(x'|x)
        trans_backward: (N,) array of transition probabilities p(x|x')
    Returns:
        new_particles: (N, 3) array of resampled particle poses
        new_weights: (N,) array of updated weights
    """

    N = particles.shape[0]
    new_particles = particles.copy()
    new_weights = old_weights.copy()

    log_dist_pre = np.log(old_weights + 1e-10)
    log_dist_post = np.log(likelihoods + 1e-10)
    log_trans_forward = np.log(trans_forward + 1e-10)
    log_trans_backward = np.log(trans_backward + 1e-10)
    alpha_array = np.empty(N, dtype=np.float64)

    for i in prange(N):
        
        num = log_dist_post[i] + log_trans_backward[i] + 1e-10
        den = log_dist_pre[i] + log_trans_forward[i] + 1e-10
        frac = np.exp(num - den)
        alpha = min(1.0, frac) if den > 0 else 1.0
        alpha_array[i] = alpha

        if np.random.rand() < alpha:
            new_particles[i] = proposed_particles[i]
            new_weights[i] = likelihoods[i]

    acc_rate = np.mean(alpha_array)
    #print("MH acceptance rate:", acc_rate)
    return new_particles, new_weights, acc_rate

#=======================================================================
# Motion model functions
#=======================================================================

@njit(cache=True, parallel=True)
def motion_model_odometry_parallel(particles_prev, particles_curr, delta, alpha):
    """
    Compute p(x_t | x_{t-1}, u_t) for all particles in parallel using odometry motion model.

    Args:
        particles_prev: (N, 3) previous particle poses [x, y, theta]
        particles_curr: (N, 3) current particle poses [x, y, theta]
        delta: array (rot1, trans, rot2) - observed odometry motion
        alpha: tuple (a1, a2, a3, a4) - motion noise parameters

    Returns:
        probs: (N,) array of motion model probabilities (normalized)
    """
    rot1, trans, rot2 = delta
    a1, a2, a3, a4 = alpha
    N = particles_prev.shape[0]
    probs = np.empty(N, dtype=np.float64)
    eps = 1e-6

    for i in prange(N):
        x_prev, y_prev, theta_prev = particles_prev[i]
        x_curr, y_curr, theta_curr = particles_curr[i]

        # Estimated motion from the particle
        dx = x_curr - x_prev
        dy = y_curr - y_prev

        trans_hat = np.sqrt(dx*dx + dy*dy)
        if trans_hat < 0.002:
            rot1_hat = 0.0
            rot2_hat = normalize_angle(theta_curr - theta_prev)
        else:
            rot1_hat = normalize_angle(np.arctan2(dy, dx) - theta_prev)
            rot2_hat = normalize_angle(theta_curr - theta_prev - rot1_hat)

        # Noise parameters
        sigma_rot1  = max(a1 * abs(rot1) + a2 * abs(trans), eps)
        sigma_trans = max(a3 * abs(trans) + a4 * (abs(rot1) + abs(rot2)), eps)
        sigma_rot2  = max(a1 * abs(rot2) + a2 * abs(trans), eps)

        # Gaussian motion likelihoods
        p1 = gaussian_prob(normalize_angle(rot1 - rot1_hat), sigma_rot1)
        p2 = gaussian_prob(trans - trans_hat, sigma_trans)
        p3 = gaussian_prob(normalize_angle(rot2 - rot2_hat), sigma_rot2)

        probs[i] = p1 * p2 * p3

    # Normalize probabilities
    #s = np.sum(probs)
    #if s > 0:
    #    probs /= s

    return probs

@njit(cache=True, parallel=True)
def apply_motion_model_parallel(particles, delta, alpha, map_data, map_resolution, origin_x, origin_y, width, height):
    rot1, trans, rot2 = delta
    a1, a2, a3, a4 = alpha
    num_particles = particles.shape[0]
    new_particles = np.empty_like(particles)

    max_attempts = 200
    nfloor = 0.00001
    #dynamic_floor = nfloor * min(1.0, trans*20 + abs(rot1) + abs(rot2))

    deltas = np.zeros((num_particles, 3), dtype=np.float64)

    for i in prange(num_particles):
        success = False
        for _ in range(max_attempts):
            r1_hat = rot1 + np.random.normal(0, a1 * abs(rot1) + a2 * abs(trans) + nfloor)
            t_hat = trans + np.random.normal(0, a3 * abs(trans) + a4 * (abs(rot1) + abs(rot2)) + nfloor)
            r2_hat = rot2 + np.random.normal(0, a1 * abs(rot2) + a2 * abs(trans) + nfloor)
            delta_hat = np.array([r1_hat, t_hat, r2_hat])
            x, y, theta = particles[i]
            x_new = x + t_hat * np.cos(theta + r1_hat)
            y_new = y + t_hat * np.sin(theta + r1_hat)
            theta_new = normalize_angle(theta + r1_hat + r2_hat)

            if is_valid_position(x_new, y_new, map_data, width, height, map_resolution, origin_x, origin_y):
                new_particles[i] = [x_new, y_new, theta_new]
                deltas[i] = delta_hat
                success = True
                break

        if not success:
            new_particles[i] = particles[i]  # fallback: keep old particle

    return new_particles, deltas


@njit(cache=True, parallel=True)
def apply_random_walk_parallel(particles, alpha_rw, map_data, map_resolution, origin_x, origin_y, width, height, walk_length):
    num_particles = particles.shape[0]
    new_particles = np.empty_like(particles)

    a1, a2, a3, a4 = alpha_rw

    for i in prange(num_particles):
        x, y, theta = particles[i]
        success = False

        for _ in range(100):  # max attempts
            #r1_hat = np.random.normal(0, (a1+a2)/walk_length)
            #t_hat = np.random.normal(0, (a3+a4)/walk_length)
            #r2_hat = np.random.normal(0, (a1 + a2)/walk_length)
            #delta_hat = np.array([r1_hat, t_hat, r2_hat])

            x_new = np.random.normal(x, a3/walk_length)
            y_new = np.random.normal(y, a4/walk_length)
            theta_new = np.random.normal(theta, a1/walk_length)

            if is_valid_position(x_new, y_new, map_data, width, height, map_resolution, origin_x, origin_y):
                new_particles[i] = [x_new, y_new, theta_new]
                success = True
                break

        if not success:
            new_particles[i] = particles[i]  # fallback: keep old particle

    return new_particles

#=======================================================================
# Resample and validation functions
#=======================================================================

@njit(cache=True)
def compute_valid_indices(particles, map_data, map_resolution, origin_x, origin_y,width, height):
    num_particles = particles.shape[0]
    valid_indices = []


    for i in range(num_particles):
        x, y = particles[i, 0], particles[i, 1]
        mx = int((x - origin_x) / map_resolution)
        my = int((y - origin_y) / map_resolution)

        if 0 <= mx < width and 0 <= my < height:
            index = my * width + mx

            if map_data[index] == 0:  # free
                valid_indices.append(i)

    return np.array(valid_indices, dtype=np.int32)

@njit(cache=True)
def is_valid_position(x, y, map_data, width, height, map_resolution, origin_x, origin_y):
    mx = int((x - origin_x) / map_resolution)
    my = int((y - origin_y) / map_resolution)

    if 0 <= mx < width and 0 <= my < height:
        index = my * width + mx
        return map_data[index] == 0
    return False

@njit(cache=True, parallel=True)
def compute_valid_mask(particles, map_data, width, height, resolution, origin_x, origin_y):
    num_particles = particles.shape[0]
    valid_mask = np.zeros(num_particles, dtype=np.bool_)

    for i in prange(num_particles):
        x, y = particles[i, 0], particles[i, 1]
        map_x = int((x - origin_x) / resolution)
        map_y = int((y - origin_y) / resolution)

        if 0 <= map_x < width and 0 <= map_y < height:
            index = map_y * width + map_x
            if map_data[index] == 0:  
                valid_mask[i] = True

    return valid_mask


@njit(cache=True)
def low_variance_resample_numba(particles, weights, N):

    """ 
    Low-variance resampling algorithm (stochastic universal sampling).
    Args:
        particles: (N, 3) array of particle poses
        weights: (N,) array of particle weights
        N: int, number of particles to resample
    Returns:
        new_particles: (N, 3) array of resampled particle poses
        new_weights: (N,) array of uniform weights after resampling 
    """

    weights = weights / np.sum(weights)  # ensure normalization
    new_particles = np.zeros_like(particles)
    new_weights = np.full(N, 1.0 / N, dtype=np.float32)

    step = 1.0 / N
    r = np.random.uniform(0.0, step)
    c = weights[0]
    i = 0

    for m in range(N):
        U = r + m * step
        while U > c and i < N - 1:
            i += 1
            c += weights[i]
        new_particles[m] = particles[i]

    return new_particles, new_weights



# NOTE: no cache=True here. This function calls compute_valid_mask, which is
# @njit(parallel=True). Caching an outer non-parallel function that calls a
# cached parallel function produces a broken on-disk cache that SIGSEGVs when
# loaded in a fresh process (numba issue with nested cached parallel kernels).
# Leaving this uncached costs ~one extra compile but is correct.
@njit
def generate_valid_particles(num_particles, map_data, map_resolution, origin_x, origin_y,width,height):
    max_trials = max(50 * num_particles, 500)
    x = np.random.uniform(origin_x, origin_x + width * map_resolution, size=max_trials)
    y = np.random.uniform(origin_y, origin_y + height * map_resolution, size=max_trials)
    theta = np.random.uniform(-np.pi, np.pi, size=max_trials)
    
    all_particles = np.column_stack((x, y, theta))
    valid_mask = compute_valid_mask(all_particles, map_data, width, height, map_resolution, origin_x, origin_y)
    valid_particles = all_particles[valid_mask]

    if valid_particles.shape[0] >= num_particles:
        return valid_particles[:num_particles]
    else:
        return valid_particles

@njit(cache=True, parallel=True)
def parallel_resample_simple(particles, weights, N):
    new_particles = np.empty_like(particles)
    cum_weights = np.cumsum(weights)
    
    for i in prange(N):
        u = np.random.rand()
        idx = np.searchsorted(cum_weights, u)
        new_particles[i] = particles[idx]
    
    return new_particles

#=============
# AMCL
#=============

@njit(cache=True)
def low_variance_resample_amcl(particles, weights, target_size):
    N = len(particles)
    new_particles = np.empty((target_size, 3), dtype=np.float32)
    
    r = np.random.uniform(0.0, 1.0 / target_size)
    c = weights[0]
    i = 0

    for m in range(target_size):
        U = r + m / target_size
        while U > c and i < N - 1:
            i += 1
            c += weights[i]
        new_particles[m] = particles[i % N]  # % N to avoid overflow

    return new_particles, np.full(target_size, 1.0/target_size)

@njit(cache=True, parallel=True)
def reinitialize_particles_numba(num_new, occupancy_map, res, origin_x, origin_y):
    new_particles = np.empty((num_new, 3), dtype=np.float32)
    valid_cells = np.argwhere(occupancy_map == 0)  # Precompute valid cells
    
    # If there are no valid cells (unlikely)
    if len(valid_cells) == 0:
        for i in prange(num_new):
            new_particles[i] = np.array([origin_x, origin_y, np.random.uniform(-np.pi, np.pi)])
        return new_particles
    
    for i in prange(num_new):
        # Sample directly from valid cells
        idx = np.random.randint(0, len(valid_cells))
        my, mx = valid_cells[idx]  # Note a ordem (y,x)
        
        x = mx * res + origin_x
        y = my * res + origin_y
        theta = np.random.uniform(-np.pi, np.pi)
        
        new_particles[i] = np.array([x, y, theta])
                
    return new_particles


@njit(cache=True)
def kld_sampling_amcl(particles, weights, bin_size_xy, bin_size_theta, epsilon, z,
                      max_samples, min_particles, random_pool, w_diff):

    """
    Adaptive KLD resampling for AMCL (as ROS amcl pf_update_resample).

    IMPORTANT:
    - weights MUST already be normalized
    - uses multinomial sampling (NOT systematic)
    - each draw is, with probability w_diff, a uniform random valid pose taken
      from random_pool instead of a resampled particle; random poses are binned
      like any other, so they count towards the KLD bound
    - KLD stopping criterion is evaluated after EVERY draw, clamped to
      [min_particles, max_samples]
    """

    sampled_particles = np.empty((max_samples, 3), dtype=np.float32)

    bins = set()

    count = 0
    required_samples = min_particles

    N = len(weights)
    n_pool = random_pool.shape[0]
    pool_idx = 0

    while count < min(required_samples, max_samples):

        # ============================================================
        # Random injection (prob. w_diff) or multinomial draw
        # ============================================================

        if w_diff > 0.0 and pool_idx < n_pool and np.random.rand() < w_diff:

            p = random_pool[pool_idx]
            pool_idx += 1

        else:

            u = np.random.rand()

            cumulative = 0.0
            idx = N - 1

            for i in range(N):
                cumulative += weights[i]

                if u <= cumulative:
                    idx = i
                    break

            p = particles[idx]

        # ============================================================
        # Wrap theta before binning
        # ============================================================

        theta = p[2]

        # ============================================================
        # Compute KLD bin
        # ============================================================

        x_bin = int(np.floor(p[0] / bin_size_xy))
        y_bin = int(np.floor(p[1] / bin_size_xy))
        theta_bin = int(np.floor(theta / bin_size_theta))

        # Fast integer hash instead of tuple
        bin_id = (
            x_bin * 73856093 ^
            y_bin * 19349663 ^
            theta_bin * 83492791
        )

        # ============================================================
        # Add particle
        # ============================================================

        sampled_particles[count] = p
        count += 1

        # ============================================================
        # Update occupied bins
        # ============================================================

        if bin_id not in bins:
            bins.add(bin_id)

        k = len(bins)

        # ============================================================
        # KLD stopping rule (re-evaluated on every draw, as in amcl)
        # ============================================================

        if k > 1:

            # Wilson-Hilferty approximation
            chi2 = (k - 1) * (
                1.0
                - 2.0 / (9.0 * (k - 1))
                + np.sqrt(2.0 / (9.0 * (k - 1))) * z
            ) ** 3

            required_samples = int(np.ceil(
                chi2 / (2.0 * epsilon)
            ))
            #print("[DEBUG] KLD sampling: k =", k, "required_samples =", required_samples)

            # Clamp to [min_particles, max_samples] (max is applied by the loop condition)
            if required_samples < min_particles:
                required_samples = min_particles

    #print("[DEBUG] Occupied bins =", len(bins))

    return sampled_particles[:count]


def initialize_gaussian_parallel(mean, cov, num_particles, distance_map, resolution, origin):
    samples = np.random.multivariate_normal(mean, cov, size=num_particles)
    particles = validate_samples(samples, distance_map, resolution, origin)
    return particles

@njit(cache=True, parallel=True)
def validate_samples(samples, distance_map, resolution, origin):
    num_particles = samples.shape[0]
    valid_particles = np.empty((num_particles, 3), dtype=np.float64)

    for i in prange(num_particles):
        sample = samples[i]
        mx = int((sample[0] - origin[0]) / resolution)
        my = int((sample[1] - origin[1]) / resolution)

        # If invalid, zero it — can adjust handling later
        if 0 <= mx < distance_map.shape[1] and 0 <= my < distance_map.shape[0] and distance_map[my, mx] < 1.0:
            valid_particles[i] = sample
        else:
            valid_particles[i] = np.array([0.0, 0.0, 0.0])  # Can post-process later

    return valid_particles