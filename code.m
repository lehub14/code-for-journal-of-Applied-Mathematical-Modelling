clear; clc; close all;
rng(42, 'twister');

% Agent Parameter Initialization
UAV_params = struct(...
    'mass', {594, 606}, ...
    'dims', {6, 6}, ...
    'output_dims', {3, 3}, ...
    'input_dims', {3, 3}, ...
    'true_A', {[zeros(3), eye(3); zeros(3), -0.3*eye(3)], ...
               [zeros(3), eye(3); zeros(3), -0.25*eye(3)]}, ...
    'true_B', {[zeros(3); eye(3)], [zeros(3); eye(3)]}, ...
    'true_C', {[eye(3), zeros(3)], [eye(3), zeros(3)]}, ...
    'type', {'UAV', 'UAV'}, ...
    'Q', {10*eye(3), 10*eye(3)}, ...
    'R', {0.01*eye(3), 0.01*eye(3)}, ...
    'gamma', {0.002, 0.002} ...
);

ASV_params = struct(...
    'mass', {500, 515, 485, 530}, ...
    'dims', {4, 4, 4, 4}, ...
    'output_dims', {2, 2, 2, 2}, ...
    'input_dims', {2, 2, 2, 2}, ...
    'true_A', {[zeros(2), eye(2); zeros(2), -0.4*eye(2)], ...
               [zeros(2), eye(2); zeros(2), -0.45*eye(2)], ...
               [zeros(2), eye(2); zeros(2), -0.35*eye(2)], ...
               [zeros(2), eye(2); zeros(2), -0.5*eye(2)]}, ...
    'true_B', {[zeros(2); eye(2)], [zeros(2); eye(2)], ...
               [zeros(2); eye(2)], [zeros(2); eye(2)]}, ...
    'true_C', {[eye(2), zeros(2)], [eye(2), zeros(2)], ...
               [eye(2), zeros(2)], [eye(2), zeros(2)]}, ...
    'type', {'ASV', 'ASV', 'ASV', 'ASV'}, ...
    'Q', {10*eye(2), 10*eye(2), 10*eye(2), 10*eye(2)}, ...
    'R', {0.01*eye(2), 0.01*eye(2), 0.01*eye(2), 0.01*eye(2)}, ...
    'gamma', {0.0015, 0.0015, 0.0015, 0.0015} ...
);

N_agents = 6;
methods = {'Proposed', 'Fixed_Time', 'Consensus_Only', 'No_Identification'};
methods_display = {'Proposed', 'Fixed-time [28]', 'Non-game method [21]', 'Model-based method [15]'};
n_methods = length(methods);
all_agents = cell(1, n_methods);

% Initialize base agent template
agent_template = repmat(struct( ...
    'id', 0, 'type', '', 'mass', 0, 'dims', 0, ...
    'output_dims', 0, 'input_dims', 0, ...
    'true_A', [], 'true_B', [], 'true_C', [], ...
    'A_hat', [], 'B_hat', [], 'C_hat', [], ...
    'Q', [], 'R', [], 'gamma', 0, ...
    'identification_complete', false, ...
    'Kp', [], 'Kd', []), 1, N_agents);

for i = 1:2
    agent_template(i).id = i;
    agent_template(i).type = UAV_params(i).type;
    agent_template(i).mass = UAV_params(i).mass;
    agent_template(i).dims = UAV_params(i).dims;
    agent_template(i).output_dims = UAV_params(i).output_dims;
    agent_template(i).input_dims = UAV_params(i).input_dims;
    agent_template(i).true_A = UAV_params(i).true_A;
    agent_template(i).true_B = UAV_params(i).true_B;
    agent_template(i).true_C = UAV_params(i).true_C;
    agent_template(i).A_hat = UAV_params(i).true_A * 0.8;
    agent_template(i).B_hat = UAV_params(i).true_B * 0.8;
    agent_template(i).C_hat = UAV_params(i).true_C;
    agent_template(i).Q = UAV_params(i).Q;
    agent_template(i).R = UAV_params(i).R;
    agent_template(i).gamma = UAV_params(i).gamma;
    agent_template(i).Kp = 2.5 * eye(UAV_params(i).output_dims);
    agent_template(i).Kd = 1.5 * eye(UAV_params(i).output_dims);
end

for i = 1:4
    idx = i + 2;
    agent_template(idx).id = idx;
    agent_template(idx).type = ASV_params(i).type;
    agent_template(idx).mass = ASV_params(i).mass;
    agent_template(idx).dims = ASV_params(i).dims;
    agent_template(idx).output_dims = ASV_params(i).output_dims;
    agent_template(idx).input_dims = ASV_params(i).input_dims;
    agent_template(idx).true_A = ASV_params(i).true_A;
    agent_template(idx).true_B = ASV_params(i).true_B;
    agent_template(idx).true_C = ASV_params(i).true_C;
    agent_template(idx).A_hat = ASV_params(i).true_A * 0.8;
    agent_template(idx).B_hat = ASV_params(i).true_B * 0.8;
    agent_template(idx).C_hat = ASV_params(i).true_C;
    agent_template(idx).Q = ASV_params(i).Q;
    agent_template(idx).R = ASV_params(i).R;
    agent_template(idx).gamma = ASV_params(i).gamma;
    agent_template(idx).Kp = 2.5 * eye(ASV_params(i).output_dims);
    agent_template(idx).Kd = 1.5 * eye(ASV_params(i).output_dims);
end

for m = 1:n_methods
    all_agents{m} = agent_template;
end

% Data-Driven Model Identification Stage
T_identify = 5;
dt_identify = 0.01;
t_identify = 0:dt_identify:T_identify;
identify_samples = length(t_identify);
identification_errors = zeros(N_agents, identify_samples);

for m = 1:n_methods
    agents = all_agents{m};
    method_name = methods{m};

    if strcmp(method_name, 'No_Identification')
        fprintf('Skipping data-driven identification for No-Identification method...\n');
        continue;
    end

    fprintf('Running data-driven identification for %s...\n', methods_display{m});

    for i = 1:N_agents
        fprintf('  Identifying Agent %d (%-4s)...\n', i, agents(i).type);

        u_identify = zeros(agents(i).input_dims, identify_samples);
        for dim = 1:agents(i).input_dims
            f1 = 0.5 + 0.1*dim;
            f2 = 1.0 + 0.2*dim;
            u_identify(dim, :) = 1.0*sin(2*pi*f1*t_identify + dim*pi/3) + ...
                                 0.5*cos(2*pi*f2*t_identify + dim*pi/4);
        end

        x_identify = zeros(agents(i).dims, identify_samples);
        y_identify = zeros(agents(i).output_dims, identify_samples);

        for k = 2:identify_samples
            dx = agents(i).true_A * x_identify(:, k-1) + ...
                 agents(i).true_B * u_identify(:, k-1);
            x_identify(:, k) = x_identify(:, k-1) + dt_identify * dx;

            measurement_noise = 0.02 * cos(0.5 * t_identify(k) + i) * ones(agents(i).output_dims, 1);
            y_identify(:, k) = agents(i).true_C * x_identify(:, k) + measurement_noise;
        end

        n = agents(i).dims;
        N_data = identify_samples - 1;
        X_data = x_identify(:, 1:N_data);
        dX_data = (x_identify(:, 2:end) - x_identify(:, 1:N_data)) / dt_identify;
        U_data = u_identify(:, 1:N_data);

        Phi = [X_data; U_data];
        Theta = dX_data;
        AB_est = Theta * Phi' / (Phi * Phi' + 0.001 * eye(size(Phi, 1)));

        A_est = AB_est(:, 1:n);
        B_est = AB_est(:, n+1:end);

        if any(real(eig(A_est)) >= 0)
            A_est = A_est - 0.1 * eye(size(A_est));
        end

        agents(i).A_hat = A_est;
        agents(i).B_hat = B_est;
        agents(i).identification_complete = true;

        A_error = norm(agents(i).A_hat - agents(i).true_A, 'fro') / ...
                  max(1, norm(agents(i).true_A, 'fro'));
        B_error = norm(agents(i).B_hat - agents(i).true_B, 'fro') / ...
                  max(1, norm(agents(i).true_B, 'fro'));
        identification_errors(i, :) = (A_error + B_error) / 2;
        fprintf('    Estimation error - A: %.4f, B: %.4f\n', A_error, B_error);
    end
    all_agents{m} = agents;
end
fprintf('Data-driven identification completed. Starting comparison simulation...\n');

% Reference Trajectories and Communication Topologies
T_preset = 30;

y_r_func = cell(N_agents, 1);
y_r_func{1} = @(t) [1.2*sin(0.5*t); 1.2*cos(0.5*t); 1.5];
y_r_func{2} = @(t) [1.2*sin(0.5*t); 1.2*cos(0.5*t); 1.8];
for i = 3:6
    y_r_func{i} = @(t) [1.2*sin(0.5*t); 1.2*cos(0.5*t)];
end

y_r_dot_func = cell(N_agents, 1);
y_r_ddot_func = cell(N_agents, 1);
for i = 1:N_agents
    if i <= 2 % UAV
        y_r_dot_func{i} = @(t) [0.6*cos(0.5*t); -0.6*sin(0.5*t); 0];
        y_r_ddot_func{i} = @(t) [-0.3*sin(0.5*t); -0.3*cos(0.5*t); 0];
    else % ASV
        y_r_dot_func{i} = @(t) [0.6*cos(0.5*t); -0.6*sin(0.5*t)];
        y_r_ddot_func{i} = @(t) [-0.3*sin(0.5*t); -0.3*cos(0.5*t)];
    end
end

topology1.adj = [0 1 0 0 0 0;
                 0 0 1 0 0 0;
                 0 0 0 1 0 0;
                 0 0 0 0 1 0;
                 0 0 0 0 0 1;
                 0 0 0 0 0 0];

topology2.adj = [0 1 0 0 0 1;
                 1 0 1 0 0 0;
                 0 1 0 1 0 0;
                 0 0 1 0 1 0;
                 0 0 0 1 0 1;
                 1 0 0 0 1 0];

topology3.adj = ones(6, 6) - eye(6);

topologies = {topology1, topology2, topology3};
topology_names = {'a', 'b', 'c'};

% Precompute neighbor indices and row sums for each topology
for topo_idx = 1:3
    topologies{topo_idx}.neighbors = cell(N_agents, 1);
    topologies{topo_idx}.row_sums = sum(topologies{topo_idx}.adj, 2);
    for i = 1:N_agents
        topologies{topo_idx}.neighbors{i} = find(topologies{topo_idx}.adj(i, :));
    end
end

figure('Position', [50, 50, 1400, 400])

% Agent positions (for aesthetic plotting)
agent_positions = [
    0,  0;   % UAV1
    0,  1;   % UAV2
    1, -1;   % ASV1
    1,  0;   % ASV2
    1,  1;   % ASV3
    2,  0    % ASV4
];

% Agent labels
agent_labels = {'UAV1', 'UAV2', 'ASV1', 'ASV2', 'ASV3', 'ASV4'};
agent_colors = lines(6);

for topo_idx = 1:3
    subplot(1, 3, topo_idx)
    hold on
    title(topology_names{topo_idx}, 'FontSize', 12, 'FontWeight', 'bold')

    % Draw agent nodes
    for i = 1:N_agents
        scatter(agent_positions(i, 1), agent_positions(i, 2), 200, ...
                agent_colors(i, :), 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 1.5)
        text(agent_positions(i, 1), agent_positions(i, 2)+0.15, agent_labels{i}, ...
             'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold')
    end

    % Draw connection lines
    adj_matrix = topologies{topo_idx}.adj;
    for i = 1:N_agents
        for j = 1:N_agents
            if adj_matrix(i, j) == 1
                dx = agent_positions(j, 1) - agent_positions(i, 1);
                dy = agent_positions(j, 2) - agent_positions(i, 2);

                if topo_idx == 2 % Ring topology is bidirectional
                    quiver(agent_positions(i, 1), agent_positions(i, 2), ...
                           dx, dy, 'MaxHeadSize', 0.3, 'Color', [0.3 0.3 0.3], ...
                           'LineWidth', 1.5, 'AutoScale', 'off', 'AutoScaleFactor', 0.9)
                else
                    dir_norm = norm([dx, dy]);
                    start_pos = agent_positions(i, :) + 0.1 * [dx, dy] / dir_norm;
                    end_pos = agent_positions(j, :) - 0.1 * [dx, dy] / dir_norm;
                    dx_adj = end_pos(1) - start_pos(1);
                    dy_adj = end_pos(2) - start_pos(2);

                    quiver(start_pos(1), start_pos(2), dx_adj, dy_adj, ...
                           'MaxHeadSize', 0.3, 'Color', [0.3 0.3 0.3], ...
                           'LineWidth', 1.5, 'AutoScale', 'off')
                end
            end
        end
    end

    % Set axes
    axis equal
    xlim([-0.5, 2.5])
    ylim([-1.5, 1.5])
    grid on
    box on
    set(gca, 'XTick', [], 'YTick', [])
    hold off
end

fprintf('\n========== Starting Comparative Method Simulation ==========\n');

T_final = 30;
dt = 0.01;
t = 0:dt:T_final;
N_steps = length(t);

% Precompute reference trajectories and reference velocities for all agents
X_ref = cell(N_agents, 1);
X_ref_dot = cell(N_agents, 1);
for i = 1:N_agents
    out_dim = agent_template(i).output_dims;
    X_ref{i} = zeros(out_dim, N_steps);
    X_ref_dot{i} = zeros(out_dim, N_steps);
    for j = 1:N_steps
        X_ref{i}(:, j) = y_r_func{i}(t(j));
        X_ref_dot{i}(:, j) = y_r_dot_func{i}(t(j));
    end
end

pos_offsets = {[1.0; 0; 0.5], [0; 1.0; -0.5], [0.8; 0.8; 0], ...
               [-0.8; 0.8; 0], [0.8; -0.8; 0], [-0.8; -0.8; 0]};
vel_offsets = {[0; 0.2; 0], [-0.2; 0; 0], [0.1; -0.1; 0], ...
               [0.1; 0.1; 0], [-0.1; 0.1; 0], [-0.1; -0.1; 0]};

all_results = struct();

for m_idx = 1:n_methods
    method_name = methods{m_idx};
    method_display = methods_display{m_idx};
    fprintf('\nRunning %s method...\n', method_display);

    agents = all_agents{m_idx};

    X = cell(N_agents, 1);
    X_hat = cell(N_agents, 1);

    for i = 1:N_agents
        dim = agents(i).dims;
        X{i} = zeros(dim, N_steps);
        X_hat{i} = zeros(dim, N_steps);

        y_ref0 = X_ref{i}(:, 1);
        y_ref_dot0 = X_ref_dot{i}(:, 1);
        p_off = pos_offsets{i};
        v_off = vel_offsets{i};

        if dim == 6 % UAV
            X{i}(:, 1) = [y_ref0 + p_off(1:3); y_ref_dot0 + v_off(1:3)];
        else % ASV
            X{i}(:, 1) = [y_ref0 + p_off(1:2); y_ref_dot0 + v_off(1:2)];
        end
        X_hat{i}(:, 1) = [y_ref0; y_ref_dot0];
    end

    u_history = cell(N_agents, 1);
    g_history = cell(N_agents, 1);
    lambda_history = cell(N_agents, 1);
    strategy_history = cell(N_agents, 1);
    cost_history = cell(N_agents, 1);

    for i = 1:N_agents
        u_history{i} = zeros(agents(i).input_dims, N_steps);
        g_history{i} = zeros(agents(i).input_dims, N_steps);
        lambda_history{i} = zeros(agents(i).dims, N_steps);
        strategy_history{i} = zeros(agents(i).input_dims, N_steps);
        cost_history{i} = zeros(1, N_steps-1);
    end

    tracking_errors = zeros(N_agents, N_steps);
    tracking_errors_real = zeros(N_agents, N_steps);
    nash_residuals = zeros(1, N_steps);
    control_magnitudes = zeros(N_agents, N_steps);
    consensus_errors = zeros(N_agents, N_steps);
    parameter_errors = zeros(N_agents, N_steps);
    game_residuals = zeros(N_agents, N_steps);
    best_response_norms = zeros(N_agents, N_steps);
    V_convergence = zeros(1, N_steps);
    measurement_noise_history = zeros(N_agents, N_steps);

    % Precompute constant parameter identification errors
    param_err_const = zeros(N_agents, 1);
    for i = 1:N_agents
        if agents(i).identification_complete
            A_error = norm(agents(i).A_hat - agents(i).true_A, 'fro') / ...
                      max(1, norm(agents(i).true_A, 'fro'));
            B_error = norm(agents(i).B_hat - agents(i).true_B, 'fro') / ...
                      max(1, norm(agents(i).true_B, 'fro'));
            param_err_const(i) = (A_error + B_error) / 2;
        end
    end

    current_topo_idx = 1;
    topo_switch_times = [0, 13.3, 26.7];
    topo_counter = 1;
    alpha_k = 0.005;

    is_proposed = strcmp(method_name, 'Proposed');
    is_fixed_time = strcmp(method_name, 'Fixed_Time');
    is_consensus_only = strcmp(method_name, 'Consensus_Only');

    for k = 1:N_steps-1
        current_time = t(k);

        if is_proposed
            if topo_counter <= length(topo_switch_times) && current_time >= topo_switch_times(topo_counter)
                current_topo_idx = mod(current_topo_idx, 3) + 1;
                topo_counter = topo_counter + 1;
            end
        else
            current_topo_idx = 3;
        end
        current_topo = topologies{current_topo_idx};

        for i = 1:N_agents
            x_i = X{i}(:, k);
            x_hat_i = X_hat{i}(:, k);

            measurement_noise = 0.02 * cos(0.5 * current_time + i);
            measurement_noise_history(i, k) = measurement_noise;

            if agents(i).dims == 6 % UAV
                pos_i = x_i(1:3);
                vel_i = x_i(4:6);
                pos_hat_i = x_hat_i(1:3);
            else % ASV
                pos_i = x_i(1:2);
                vel_i = x_i(3:4);
                pos_hat_i = x_hat_i(1:2);
            end

            y_ref_i = X_ref{i}(:, k);
            y_ref_dot_i = X_ref_dot{i}(:, k);

            e_pos = pos_i - y_ref_i;
            e_vel = vel_i - y_ref_dot_i;

            tracking_errors_real(i, k) = norm(e_pos);
            tracking_errors(i, k) = norm(pos_hat_i - y_ref_i);

            neighbors = current_topo.neighbors{i};
            consensus_error_pos = zeros(size(e_pos));

            if ~isempty(neighbors) && ~is_consensus_only
                for j_idx = 1:length(neighbors)
                    j = neighbors(j_idx);
                    x_j = X{j}(:, k);
                    if agents(j).dims == 6
                        pos_j = x_j(1:3);
                    else
                        pos_j = x_j(1:2);
                    end
                    min_pos_dim = min(length(pos_i), length(pos_j));
                    consensus_error_pos(1:min_pos_dim) = consensus_error_pos(1:min_pos_dim) + ...
                        (pos_i(1:min_pos_dim) - pos_j(1:min_pos_dim));
                end
                consensus_error_pos = consensus_error_pos / length(neighbors);
                consensus_errors(i, k) = norm(consensus_error_pos);
            end

            if k > 1 && ~is_consensus_only
                lambda_i = lambda_history{i}(:, k);
                e_i_hat = pos_hat_i - y_ref_i;
                d_lambda = -agents(i).A_hat' * lambda_i ...
                          - agents(i).C_hat' * (agents(i).Q * e_i_hat + ...
                            agents(i).gamma * consensus_error_pos);
                lambda_history{i}(:, k+1) = lambda_i - dt * d_lambda;
            else
                lambda_history{i}(:, k+1) = zeros(agents(i).dims, 1);
            end

            u_i = u_history{i}(:, k);

            if ~is_consensus_only
                gradient = 2 * agents(i).R * u_i + agents(i).B_hat' * lambda_history{i}(:, k+1);
                if is_proposed && current_time < T_preset
                    time_penalty = 1 / (T_preset - current_time + 0.1);
                    if length(gradient) >= length(e_pos)
                        gradient(1:length(e_pos)) = gradient(1:length(e_pos)) + time_penalty * e_pos;
                    else
                        gradient = gradient + time_penalty * e_pos(1:length(gradient));
                    end
                elseif is_fixed_time
                    time_penalty = 0.1;
                    if length(gradient) >= length(e_pos)
                        gradient(1:length(e_pos)) = gradient(1:length(e_pos)) + time_penalty * e_pos;
                    end
                end
            else
                gradient = 2 * agents(i).R * u_i;
            end

            g_history{i}(:, k+1) = gradient;

            tracking_cost = e_pos' * agents(i).Q * e_pos;
            control_cost = u_i' * agents(i).R * u_i;
            consensus_cost = agents(i).gamma * norm(consensus_error_pos)^2;
            cost_history{i}(k) = tracking_cost + control_cost + consensus_cost;
        end

        g_next = cell(N_agents, 1);
        for i = 1:N_agents
            neighbors = current_topo.neighbors{i};
            g_sum = zeros(agents(i).input_dims, 1);
            total_weight = 0;
            denom = current_topo.row_sums(i) + eps;

            for j_idx = 1:length(neighbors)
                j = neighbors(j_idx);
                weight = current_topo.adj(i, j) / denom;
                g_j = g_history{j}(:, k+1);
                if length(g_j) == length(g_sum)
                    g_sum = g_sum + weight * g_j;
                else
                    min_dim = min(length(g_sum), length(g_j));
                    g_sum(1:min_dim) = g_sum(1:min_dim) + weight * g_j(1:min_dim);
                end
                total_weight = total_weight + weight;
            end

            self_weight = 1 - total_weight;
            g_sum = g_sum + self_weight * g_history{i}(:, k+1);

            if k > 1 && ~is_consensus_only
                momentum = 0.9;
                g_next{i} = g_sum + momentum * (g_sum - g_history{i}(:, k));
            else
                g_next{i} = g_sum;
            end
        end

        for i = 1:N_agents
            x_i = X{i}(:, k);
            if agents(i).dims == 6
                pos_i = x_i(1:3);
                vel_i = x_i(4:6);
            else
                pos_i = x_i(1:2);
                vel_i = x_i(3:4);
            end

            e_pos = pos_i - X_ref{i}(:, k);
            e_vel = vel_i - X_ref_dot{i}(:, k);

            u_pd = -agents(i).Kp * e_pos - agents(i).Kd * e_vel;

            neighbors = current_topo.neighbors{i};
            consensus_error_pos = zeros(size(e_pos));
            if ~isempty(neighbors)
                for j_idx = 1:length(neighbors)
                    j = neighbors(j_idx);
                    x_j = X{j}(:, k);
                    if agents(j).dims == 6
                        pos_j = x_j(1:3);
                    else
                        pos_j = x_j(1:2);
                    end
                    min_dim = min(length(pos_i), length(pos_j));
                    consensus_error_pos(1:min_dim) = consensus_error_pos(1:min_dim) + ...
                        (pos_i(1:min_dim) - pos_j(1:min_dim));
                end
                consensus_error_pos = consensus_error_pos / length(neighbors);
            end
            u_consensus = -agents(i).gamma * consensus_error_pos;

            if ~is_consensus_only
                if is_proposed && current_time < T_preset
                    step_size = alpha_k * (1 / (T_preset - current_time + 0.1));
                    u_game = -step_size * g_next{i};
                elseif is_fixed_time
                    step_size = alpha_k * 0.1;
                    u_game = -step_size * g_next{i};
                else
                    u_game = zeros(size(u_pd));
                end
            else
                u_game = zeros(size(u_pd));
            end

            if is_proposed && current_time < T_preset
                time_accel = 10 * (T_preset / (T_preset - current_time + 0.1))^0.5;
                u_preset = -time_accel * (e_pos + 0.5 * e_vel);
            else
                u_preset = zeros(size(u_pd));
            end

            u_combined = u_pd + u_consensus + u_game + u_preset;

            if strcmp(agents(i).type, 'UAV')
                u_max = 8.0;
            else
                u_max = 5.0;
            end
            u_combined = max(min(u_combined, u_max), -u_max);

            u_history{i}(:, k+1) = u_combined;
            strategy_history{i}(:, k+1) = u_combined;
            control_magnitudes(i, k) = norm(u_combined);
            game_residuals(i, k) = norm(g_history{i}(:, k+1));

            if k > 1
                best_response_norms(i, k) = norm(u_combined - u_history{i}(:, k));
            end

            if strcmp(method_name, 'No-Identification')
                A_used = agents(i).true_A;
                B_used = agents(i).true_B;
            else
                A_used = agents(i).A_hat;
                B_used = agents(i).B_hat;
            end

            disturbance = 0.02 * sin(0.5*current_time + i) * ones(agents(i).dims, 1);
            dX_real = A_used * x_i + B_used * u_combined + disturbance;
            X{i}(:, k+1) = x_i + dt * dX_real;

            x_hat_current = X_hat{i}(:, k);
            dX_hat = agents(i).A_hat * x_hat_current + agents(i).B_hat * u_combined;
            X_hat{i}(:, k+1) = x_hat_current + dt * dX_hat;
        end

        nash_residuals(k) = compute_nash_residual_method(...
            X, u_history, agents, k, current_topo, X_ref, current_time, T_preset, method_name);
        V_convergence(k) = compute_lyapunov_function_method(...
            X, X_ref, agents, k, current_topo, method_name);
        parameter_errors(:, k) = param_err_const;

        if mod(k, 2000) == 0
            current_errors = tracking_errors_real(:, k);
            fprintf('  Time: %.1fs | Average tracking error: %.4f\n', current_time, mean(current_errors));
        end
    end

    for i = 1:N_agents
        if agents(i).dims == 6
            pos_i = X{i}(1:3, end);
        else
            pos_i = X{i}(1:2, end);
        end
        tracking_errors_real(i, end) = norm(pos_i - X_ref{i}(:, end));
        tracking_errors(i, end) = tracking_errors_real(i, end);
    end

    conv_threshold = 0.05;
    conv_times = zeros(N_agents, 1);
    steady_state_errors = zeros(N_agents, 1);

    for i = 1:N_agents
        steady_start = max(1, floor(0.875 * N_steps));
        if steady_start <= N_steps
            steady_state_errors(i) = mean(tracking_errors_real(i, steady_start:end));
        else
            steady_state_errors(i) = tracking_errors_real(i, end);
        end

        max_idx = min(floor(T_preset/dt), N_steps-100);
        conv_times(i) = T_final;
        for idx = 100:max_idx
            window_errors = tracking_errors_real(i, idx:min(idx+100, N_steps));
            if all(window_errors < conv_threshold) && mean(window_errors) < conv_threshold/2
                conv_times(i) = t(idx);
                break;
            end
        end
    end

    control_energy = zeros(N_agents, 1);
    final_costs = zeros(N_agents, 1);
    for i = 1:N_agents
        control_energy(i) = sum(sum(u_history{i}.^2, 1)) * dt;
        final_costs(i) = cost_history{i}(end);
    end

    all_results.(method_name) = struct(...
        'tracking_errors_real', tracking_errors_real, ...
        'tracking_errors', tracking_errors, ...
        'nash_residuals', nash_residuals, ...
        'control_magnitudes', control_magnitudes, ...
        'consensus_errors', consensus_errors, ...
        'parameter_errors', parameter_errors, ...
        'game_residuals', game_residuals, ...
        'best_response_norms', best_response_norms, ...
        'V_convergence', V_convergence, ...
        'cost_history', {cost_history}, ...
        'X', {X}, ...
        'u_history', {u_history}, ...
        'strategy_history', {strategy_history}, ...
        'conv_times', conv_times, ...
        'steady_state_errors', steady_state_errors, ...
        'control_energy', control_energy, ...
        'avg_conv_time', mean(conv_times), ...
        'avg_steady_error', mean(steady_state_errors), ...
        'total_control_energy', sum(control_energy), ...
        'final_nash_residual', nash_residuals(end-1));

    fprintf('%s completed:\n', method_display);
    fprintf('  Average convergence time: %.2f s\n', mean(conv_times));
    fprintf('  Average steady-state error: %.6f\n', mean(steady_state_errors));
    fprintf('  Total control energy: %.4f\n', sum(control_energy));
end

% Figure 1: Tracking Error Convergence Analysis
figure('Position', [50, 50, 1200, 800])

subplot(1, 2, 1)
hold on
colors = lines(N_agents);
for i = 1:N_agents
    plot(t, tracking_errors_real(i, :), 'LineWidth', 1.5, 'Color', colors(i, :))
end
title('Real Tracking Error Convergence (All Agents)', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Time (s)', 'FontSize', 11)
ylabel('Tracking Error (m)', 'FontSize', 11)
grid on
set(gca, 'YScale', 'log')
legend(agent_labels, 'Location', 'best', 'NumColumns', 2)
hold off

subplot(1, 2, 2)
hold on
for i = 1:N_agents
    plot(t(1:end-1), game_residuals(i, 1:end-1), 'LineWidth', 1.5, 'Color', colors(i, :))
end
title('Game Gradient Convergence', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Time (s)', 'FontSize', 11)
ylabel('$\nabla_{u_i} \hat{J}_i$', 'Interpreter', 'latex', 'FontSize', 11)
grid on
set(gca, 'YScale', 'log')
legend(agent_labels, 'Location', 'best', 'NumColumns', 2)
hold off

% Figure 2: Combined 3D Trajectory Tracking
figure('Position', [100, 100, 1000, 800])
hold on

ref_t = linspace(0, T_final, 500);
for i = 3:6
    ref = zeros(2, length(ref_t));
    for j = 1:length(ref_t)
        ref(:, j) = y_r_func{i}(ref_t(j));
    end
    plot3(ref(1, :), ref(2, :), zeros(1, length(ref_t)), ':', 'LineWidth', 1.5, ...
          'Color', [0.7 0.7 0.7], 'HandleVisibility', 'off')
end

for i = 1:2
    plot3(X{i}(1, 1:20:end), X{i}(2, 1:20:end), X{i}(3, 1:20:end), ...
          'LineWidth', 2.5, 'Color', colors(i, :), ...
          'DisplayName', sprintf('UAV%d', i))
    plot3(X{i}(1, 1), X{i}(2, 1), X{i}(3, 1), 'o', 'MarkerSize', 10, ...
          'MarkerFaceColor', colors(i, :), 'MarkerEdgeColor', 'k', 'LineWidth', 2, ...
          'HandleVisibility', 'off')
    plot3(X{i}(1, end), X{i}(2, end), X{i}(3, end), 's', 'MarkerSize', 12, ...
          'MarkerFaceColor', colors(i, :), 'MarkerEdgeColor', 'k', 'LineWidth', 2, ...
          'HandleVisibility', 'off')
end

for i = 3:6
    plot3(X{i}(1, 1:20:end), X{i}(2, 1:20:end), zeros(1, ceil((N_steps-1)/20)+1), ...
          'LineWidth', 2.0, 'Color', colors(i, :), ...
          'DisplayName', sprintf('ASV%d', i-2))
    plot3(X{i}(1, 1), X{i}(2, 1), 0, '^', 'MarkerSize', 10, ...
          'MarkerFaceColor', colors(i, :), 'MarkerEdgeColor', 'k', 'LineWidth', 2, ...
          'HandleVisibility', 'off')
    plot3(X{i}(1, end), X{i}(2, end), 0, 'v', 'MarkerSize', 12, ...
          'MarkerFaceColor', colors(i, :), 'MarkerEdgeColor', 'k', 'LineWidth', 2, ...
          'HandleVisibility', 'off')
end

xlabel('$x_i$', 'Interpreter', 'latex', 'FontSize', 12)
ylabel('$y_i$', 'Interpreter', 'latex', 'FontSize', 12)
zlabel('$z_i$', 'Interpreter', 'latex', 'FontSize', 12)
grid on
view(35, 25)
legend('Location', 'best', 'NumColumns', 2)
axis equal
hold off

% Figure 3: Control and Strategy Analysis
figure('Position', [150, 150, 1200, 800])
sgtitle('Control and Strategy Analysis', 'FontSize', 14, 'FontWeight', 'bold')

subplot(1, 2, 1)
hold on
for i = 1:N_agents
    strat_norm = sqrt(sum(strategy_history{i}.^2, 1));
    plot(t, strat_norm, 'LineWidth', 1.5, 'Color', colors(i, :))
end
title('Control Strategy Norm Evolution', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Time (s)', 'FontSize', 11)
ylabel('Strategy Norm $\|u_i\|$', 'Interpreter', 'latex', 'FontSize', 11)
grid on
legend(agent_labels, 'Location', 'best', 'NumColumns', 2)
hold off

subplot(1, 2, 2)
bar(1:N_agents, final_costs, 'FaceColor', [0.8 0.4 0.2], 'FaceAlpha', 0.8)
title('Final Cost Comparison', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Agent ID', 'FontSize', 11)
ylabel('Final Cost $J(u_i)$', 'Interpreter', 'latex', 'FontSize', 11)
grid on
xticks(1:N_agents)
xticklabels(agent_labels)

% Figure 4: Cost Function Evolution (a) & Velocity Tracking Error (b)
fig4_cost = all_results.Consensus_Only.cost_history;
fig4_X = all_results.Consensus_Only.X;
line_styles_a = {'--', '-', '-.', '-', ':', '-'};
line_styles_b = {'-', ':', '-.', '--', '-', '-'};

fig4_handle = figure('Position', [150, 150, 933, 400], 'Color', 'w');

% Subplot a: Cost J(u)
ax_a = subplot(1, 2, 1);
set(ax_a, 'Position', [0.1168, 0.1500, 0.3215, 0.7250]);
hold(ax_a, 'on');
for i = 1:N_agents
    plot(ax_a, t(1:end-1), fig4_cost{i}(:), ...
         'LineStyle', line_styles_a{i}, 'LineWidth', 1.4, 'Color', colors(i, :));
end
set(ax_a, 'YScale', 'log', 'Box', 'on', 'FontSize', 10, 'TickDir', 'in');
grid(ax_a, 'off');
xlim(ax_a, [0, T_final]);
ylim(ax_a, [1e-2, 13]);
xticks(ax_a, 0:5:30);
yticks(ax_a, [1e-2, 1e-1, 1e0, 1e1]);
title(ax_a, 'a', 'FontSize', 11.5, 'FontWeight', 'normal');
xlabel(ax_a, 'Time (s)', 'Interpreter', 'latex', 'FontSize', 11.5);
ylabel(ax_a, 'Cost J(u)', 'Interpreter', 'latex', 'FontSize', 11.5);
lgd_a = legend(ax_a, agent_labels, 'NumColumns', 2, ...
               'Interpreter', 'latex', 'FontSize', 9);
lgd_a.ItemTokenSize = [24, 18];
set(lgd_a, 'Position', [0.2733, 0.7125, 0.1543, 0.1375]);
hold(ax_a, 'off');

% Subplot b: Velocity Tracking Error ||v - v_ref||
ax_b = subplot(1, 2, 2);
set(ax_b, 'Position', [0.5059, 0.1525, 0.3344, 0.7200]);
hold(ax_b, 'on');
for i = 1:N_agents
    if agents(i).dims == 6
        v_i = fig4_X{i}(4:6, :);
    else
        v_i = fig4_X{i}(3:4, :);
    end
    vel_err = sqrt(sum((v_i - X_ref_dot{i}).^2, 1));
    vel_err(end) = 0;
    plot(ax_b, t, vel_err, ...
         'LineStyle', line_styles_b{i}, 'LineWidth', 1.4, 'Color', colors(i, :));
end
set(ax_b, 'YScale', 'linear', 'Box', 'on', 'FontSize', 10, 'TickDir', 'in');
grid(ax_b, 'off');
xlim(ax_b, [0, T_final]);
ylim(ax_b, [0.0042, 1.2]);
xticks(ax_b, 0:5:30);
yticks(ax_b, 0.2:0.2:1.2);
title(ax_b, 'b', 'FontSize', 11.5, 'FontWeight', 'normal');
xlabel(ax_b, 'Time (s)', 'Interpreter', 'latex', 'FontSize', 12);
ylabel(ax_b, '$\|v - v_{ref}\|$', 'Interpreter', 'latex', 'FontSize', 12);
lgd_b = legend(ax_b, agent_labels, 'NumColumns', 1, ...
               'Interpreter', 'latex', 'FontSize', 9);
lgd_b.ItemTokenSize = [24, 18];
set(lgd_b, 'Position', [0.7460, 0.5625, 0.0761, 0.2600]);
hold(ax_b, 'off');

% Figure 6: Data-Driven Identification and Game Coupling Analysis
figure('Position', [300, 300, 1200, 600])
sgtitle('Data-Driven Identification and Game Coupling Analysis', 'FontSize', 14, 'FontWeight', 'bold')

subplot(1, 2, 1)
hold on
for i = 1:length(topo_switch_times)
    xline(topo_switch_times(i), 'g--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
end
plot(t, mean(tracking_errors_real, 1), 'b-', 'LineWidth', 2)
plot(t, mean(tracking_errors, 1), 'r--', 'LineWidth', 1.5)
title('Topology Switching Impact', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Time (s)', 'FontSize', 11)
ylabel('Average Tracking Error', 'FontSize', 11)
grid on
set(gca, 'YScale', 'log')
legend({'State Error', 'Estimation Error'}, 'Location', 'best')
hold off

subplot(1, 2, 2)
coupling_matrix = zeros(N_agents, N_agents);
for i = 1:N_agents
    for j = 1:N_agents
        if i ~= j && N_steps == length(tracking_errors_real(i, :))
            coupling_matrix(i, j) = mean(abs(tracking_errors_real(i, :) - tracking_errors_real(j, :)));
        end
    end
end

imagesc(coupling_matrix)
colorbar
title('Agent Game Coupling Strength', 'FontSize', 12, 'FontWeight', 'bold')
xlabel('Agent ID', 'FontSize', 11)
ylabel('Agent ID', 'FontSize', 11)
xticks(1:N_agents)
yticks(1:N_agents)
xticklabels({'U1', 'U2', 'A1', 'A2', 'A3', 'A4'})
yticklabels({'U1', 'U2', 'A1', 'A2', 'A3', 'A4'})

fprintf('\n========== Plotting Comparison Figures ==========\n');

method_colors = [
    0,      0.4470, 0.7410;
    0.8500, 0.3250, 0.0980;
    0.9290, 0.6940, 0.1250;
    0.4940, 0.1840, 0.5560
];
method_line_styles = {'-', '--', ':', '-.'};

figure('Position', [150, 150, 1400, 500])
topo_switch_times = [0, 13.3, 26.7];
topo_names = {'Tree', 'Ring', 'Full'};

hold on
for m = 1:n_methods
    method_name = methods{m};
    avg_tracking_error = mean(all_results.(method_name).tracking_errors_real, 1);
    plot(t, avg_tracking_error, ...
         'LineWidth', 2, ...
         'Color', method_colors(m, :), ...
         'LineStyle', method_line_styles{m}, ...
         'DisplayName', methods_display{m});
end

for i = 1:length(topo_switch_times)
    xline(topo_switch_times(i), 'k--', 'LineWidth', 1.5, 'HandleVisibility', 'off');
    if i <= length(topo_names)
        text(topo_switch_times(i)+0.5, max(ylim)*0.9, topo_names{i}, ...
             'FontSize', 10, 'FontWeight', 'bold', 'BackgroundColor', 'white');
    end
end

title('Comparison of average tracking error under topology switching', 'FontSize', 14, 'FontWeight', 'bold')
xlabel('Time (s)', 'FontSize', 12)
ylabel('Average Tracking Error (m)', 'FontSize', 12)
grid on
set(gca, 'YScale', 'log')
legend('Location', 'northeast', 'FontSize', 10)
xlim([0, T_final])
hold off

save('comparison_results.mat', 'all_results', 'methods', 'methods_display', 't', 'T_preset', 'topo_switch_times');
fprintf('\nComparison results saved to comparison_results.mat\n');

fprintf('\n========== Performance Summary ==========\n');
fprintf('%-20s %-15s %-15s %-15s %-15s\n', 'Method', 'Conv Time (s)', 'Steady Error', 'Control Energy', 'Nash Residual');
fprintf('%s\n', repmat('-', 85, 1));

for m = 1:n_methods
    method_name = methods{m};
    results = all_results.(method_name);
    fprintf('%-20s %-15.2f %-15.6f %-15.2f %-15.6f\n', ...
            methods_display{m}, ...
            results.avg_conv_time, ...
            results.avg_steady_error, ...
            results.total_control_energy, ...
            results.final_nash_residual);
end

% Local Helper Functions
function residual = compute_nash_residual_method(X, u_history, agents, k, topology, X_ref, t, T_preset, method_name)
    N = length(agents);
    grad_norms = zeros(N, 1);
    is_consensus_only = strcmp(method_name, 'Consensus_Only');
    is_proposed = strcmp(method_name, 'Proposed');

    for i = 1:N
        if k <= size(X{i}, 2) && k <= size(u_history{i}, 2)
            x_i = X{i}(:, k);
            if agents(i).dims == 6
                pos_i = x_i(1:3);
            else
                pos_i = x_i(1:2);
            end

            y_ref_i = X_ref{i}(:, k);
            neighbors = topology.neighbors{i};

            consensus_grad = zeros(size(pos_i));
            if ~isempty(neighbors) && ~is_consensus_only
                for j_idx = 1:length(neighbors)
                    j = neighbors(j_idx);
                    if k <= size(X{j}, 2)
                        x_j = X{j}(:, k);
                        if agents(j).dims == 6
                            pos_j = x_j(1:3);
                        else
                            pos_j = x_j(1:2);
                        end
                        min_dim = min(length(pos_i), length(pos_j));
                        consensus_grad(1:min_dim) = consensus_grad(1:min_dim) + ...
                            (pos_i(1:min_dim) - pos_j(1:min_dim));
                    end
                end
                consensus_grad = consensus_grad / length(neighbors);
            end

            u_i = u_history{i}(:, k);
            e_i = pos_i - y_ref_i;

            if is_consensus_only
                total_grad = 2 * agents(i).R * u_i;
            else
                lambda_i = zeros(agents(i).dims, 1);
                if agents(i).dims == 6
                    lambda_i(1:3) = -2 * agents(i).Q * e_i;
                else
                    lambda_i(1:2) = -2 * agents(i).Q * e_i;
                end
                total_grad = 2 * agents(i).R * u_i + agents(i).B_hat' * lambda_i + ...
                             2 * agents(i).gamma * consensus_grad;
            end

            if is_proposed && t < T_preset
                time_penalty = 5 / (T_preset - t + 0.1)^1.5;
                total_grad = total_grad + time_penalty * e_i;
            end

            grad_norms(i) = norm(total_grad);
        end
    end

    residual = mean(grad_norms);
end

function V = compute_lyapunov_function_method(X, X_ref, agents, k, topology, method_name)
    N = length(agents);
    V = 0;
    is_consensus_only = strcmp(method_name, 'Consensus_Only');

    for i = 1:N
        if k <= size(X{i}, 2)
            x_i = X{i}(:, k);
            if agents(i).dims == 6
                pos_i = x_i(1:3);
            else
                pos_i = x_i(1:2);
            end

            e_i = pos_i - X_ref{i}(:, k);
            V = V + 0.5 * (e_i' * agents(i).Q * e_i);

            if ~is_consensus_only
                neighbors = topology.neighbors{i};
                for j_idx = 1:length(neighbors)
                    j = neighbors(j_idx);
                    if k <= size(X{j}, 2)
                        x_j = X{j}(:, k);
                        if agents(j).dims == 6
                            pos_j = x_j(1:3);
                        else
                            pos_j = x_j(1:2);
                        end
                        min_dim = min(length(pos_i), length(pos_j));
                        diff_pos = pos_i(1:min_dim) - pos_j(1:min_dim);
                        V = V + 0.5 * agents(i).gamma * sum(diff_pos.^2);
                    end
                end
            end
        end
    end

    if N > 0
        V = V / N;
    end
end