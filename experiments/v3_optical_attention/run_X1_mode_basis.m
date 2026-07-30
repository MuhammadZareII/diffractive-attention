function results = run_X1_mode_basis(seed)
% RUN_X1_MODE_BASIS  X1 -- Finite-aperture mode basis at the paper geometry.
%
%   results = run_X1_mode_basis()        % uses the default seed
%   results = run_X1_mode_basis(1234)
%
% Question: how many orthonormal spatial modes survive propagation across the
% 171.4 mm aperture, and what is the eigenvalue spectrum?
%
% Method. Build the propagate-and-truncate operator
%       T = P_ap . Prop(z) . E_ap
% where E_ap embeds a 32x32 aperture field in a large zero grid, Prop(z) is
% `asm_propagate` (the engine kernel -- NOT reimplemented here), and P_ap
% crops back to the central 32x32. T is assembled column-by-column by pushing
% each of the 1024 aperture basis vectors through it. T'T is Hermitian PSD
% with eigenvalues in [0,1]; its eigenvectors are the discrete analogue of the
% prolate spheroidal modes and its eigenvalues are per-mode power throughput.
%
% EMBEDDING GRID. `asm_propagate` pads by pad_factor = 2 internally, so a bare
% 32x32 call would leave only 16 elements (85.7 mm) of guard band -- comparable
% to the diffraction spread lambda*z/D = 50 mm at z = 800 mm, i.e. wrap-around
% contamination. We therefore embed the aperture in a GRID x GRID zero field
% (default 256, = 1371 mm) before calling the engine kernel, and crop after.
% The kernel itself is untouched.
%
% Outputs: v3_results/X1_mode_basis/{data.csv,summary.json,raw.mat,fig_*}
% Also writes v3_results/X1_mode_basis/mode_basis.mat, consumed by X2 and X3.

t_start = tic;
cfg = v3_config();
if nargin < 1 || isempty(seed), seed = cfg.seed_default; end
rng(seed);
addpath(cfg.room_editor, cfg.exp_root);

GRID   = 256;                       % embedding grid (elements)
N      = cfg.N_ap;                  % 32
M      = N * N;                     % 1024
a_half_mm = cfg.aperture_mm / 2;    % 85.71 mm, half-aperture

z_list   = [50, 100, 171.4, 250, 400, 800];
eps_list = [0.01, 0.05, 0.10];

% aperture window inside the embedding grid (1-indexed)
r0 = floor((GRID - N) / 2) + 1;  r1 = r0 + N - 1;

n_z = numel(z_list);
lam_all   = zeros(M, n_z);
V_all     = cell(1, n_z);
rows      = {};

fprintf('[X1] building propagate-and-truncate operators (GRID=%d)\n', GRID);

for iz = 1:n_z
    z = z_list(iz);
    T = complex(zeros(M, M));
    buf = complex(zeros(GRID, GRID));
    for p = 1:M
        [pr, pc] = ind2sub([N N], p);
        buf(:) = 0;
        buf(r0 + pr - 1, r0 + pc - 1) = 1;
        out = asm_propagate(buf, z, cfg.dx_mm, cfg.lambda_mm);
        crop = out(r0:r1, r0:r1);
        T(:, p) = crop(:);
    end

    % T'T -- Hermitian by construction; symmetrise to kill round-off asymmetry
    G = T' * T;
    G = (G + G') / 2;
    [V, D] = eig(G, 'vector');
    [lam, ord] = sort(real(D), 'descend');
    V = V(:, ord);
    lam = max(lam, 0);                 % clamp tiny negative round-off

    lam_all(:, iz) = lam;
    V_all{iz}      = V;

    % ── metrics ────────────────────────────────────────────────────────
    N_F_half = a_half_mm^2 / (cfg.lambda_mm * z);                 % half-aperture convention
    N_F_full = cfg.aperture_mm^2 / (cfg.lambda_mm * z);           % physics.py::aperture_analysis convention
    pr_rank  = sum(lam)^2 / sum(lam.^2);                          % participation ratio

    counts = zeros(1, numel(eps_list));
    for ie = 1:numel(eps_list)
        counts(ie) = sum(lam > 1 - eps_list(ie));
    end

    fprintf(['[X1] z=%7.1f mm  N_F(half)=%7.2f  lam_max=%.4f  ' ...
             'n(1%%)=%4d n(5%%)=%4d n(10%%)=%4d  PR=%7.1f\n'], ...
            z, N_F_half, lam(1), counts(1), counts(2), counts(3), pr_rank);

    for ie = 1:numel(eps_list)
        rows{end+1} = table(string("X1"), z, N_F_half, N_F_full, ...
            eps_list(ie), counts(ie), pr_rank, lam(1), sum(lam), ...
            2*N_F_half, (2*N_F_half)^2, ...
            'VariableNames', {'experiment','z_mm','N_F_half','N_F_full', ...
                'epsilon','usable_modes','participation_ratio','lambda_max', ...
                'lambda_sum','heuristic_1D_2NF','heuristic_2D_2NF_squared'}); %#ok<AGROW>
    end
end

data = vertcat(rows{:});

% ── spectra CSV (one row per (z, mode index)) ───────────────────────────
spec_rows = cell(1, n_z);
for iz = 1:n_z
    idx = (1:M)';
    spec_rows{iz} = table(repmat(z_list(iz), M, 1), idx, lam_all(:, iz), ...
        'VariableNames', {'z_mm','mode_index','eigenvalue'});
end
spectra = vertcat(spec_rows{:});

out_dir = fullfile(cfg.results_root, 'X1_mode_basis');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
writetable(spectra, fullfile(out_dir, 'data_spectra.csv'));

% ── mode basis export for X2 / X3 ───────────────────────────────────────
% Operating distance for the default K=3, L=40 mm stack is K*L = 120 mm; the
% nearest swept distance is 100 mm. We export every z so downstream scripts
% choose explicitly rather than inheriting a hidden default.
mode_basis = struct('z_list', z_list, 'V', {V_all}, 'lambda', lam_all, ...
                    'N_ap', N, 'grid', GRID, 'seed', seed);
save(fullfile(out_dir, 'mode_basis.mat'), '-struct', 'mode_basis', '-v7.3');

% ── figures ─────────────────────────────────────────────────────────────
fh = figure('Position', [100 100 760 520]);
semilogy(lam_all, 'LineWidth', 1.4); grid on;
xlabel('mode index n'); ylabel('eigenvalue \lambda_n of T^H T');
title('X1: finite-aperture eigenvalue spectra, 32\times32 @ 171.4 mm, 28 GHz');
legend(arrayfun(@(z) sprintf('z = %.1f mm', z), z_list, 'UniformOutput', false), ...
       'Location', 'southwest');
ylim([1e-12 2]); xlim([1 M]);
v3_savefig(fh, out_dir, 'eigenvalue_spectra');

fh = figure('Position', [100 100 760 560]);
NF = arrayfun(@(z) a_half_mm^2 / (cfg.lambda_mm * z), z_list);
[NFs, o] = sort(NF);
emp = zeros(1, n_z); pr = zeros(1, n_z);
for iz = 1:n_z
    emp(iz) = sum(lam_all(:, iz) > 1 - 0.05);
    pr(iz)  = sum(lam_all(:, iz))^2 / sum(lam_all(:, iz).^2);
end
loglog(NFs, 2*NFs, 'k--', 'LineWidth', 1.6); hold on;
loglog(NFs, (2*NFs).^2, 'k:', 'LineWidth', 1.6);
loglog(NFs, emp(o), 'o-', 'LineWidth', 1.8, 'MarkerFaceColor', 'auto');
loglog(NFs, pr(o),  's-', 'LineWidth', 1.8);
yline(M, 'r-.', 'M_{cell} = 1024');
grid on; xlabel('Fresnel number N_F = a^2/(\lambda z),  a = half-aperture');
ylabel('mode count');
legend({'(i) 1-D heuristic 2N_F', '(ii) naive 2-D square (2N_F)^2', ...
        '(iii) empirical usable modes (\epsilon = 0.05, full 2-D eigenspectrum)', ...
        '(iv) participation-ratio effective rank', 'aperture cell count'}, ...
       'Location', 'northwest');
title('X1: usable modes vs Fresnel number (1-D heuristic NOT a 2-D count)');
v3_savefig(fh, out_dir, 'usable_modes_vs_NF');

runtime = toc(t_start);

results = struct();
for ie = 1:numel(eps_list)
    key = sprintf('usable_modes_eps%02d', round(eps_list(ie)*100));
    results.(key) = arrayfun(@(iz) sum(lam_all(:, iz) > 1 - eps_list(ie)), 1:n_z);
end
results.participation_ratio = pr;
results.lambda_max          = lam_all(1, :);
results.z_list_mm           = z_list;
results.N_F_half            = NF;

summary = struct( ...
  'experiment', 'X1_mode_basis', ...
  'status', 'ran', ...
  'config', struct('lambda_mm', cfg.lambda_mm, 'dx_mm', cfg.dx_mm, ...
                   'N_ap', N, 'M_cell', M, 'aperture_mm', cfg.aperture_mm, ...
                   'embedding_grid', GRID, 'z_list_mm', z_list, ...
                   'epsilon_list', eps_list, 'seed', seed), ...
  'results', results, ...
  'units', struct('usable_modes_eps01', 'dimensionless (count)', ...
                  'usable_modes_eps05', 'dimensionless (count)', ...
                  'usable_modes_eps10', 'dimensionless (count)', ...
                  'participation_ratio', 'dimensionless (effective rank)', ...
                  'lambda_max', 'dimensionless (power throughput, <=1)', ...
                  'z_list_mm', 'mm', 'N_F_half', 'dimensionless'), ...
  'runtime_s', runtime, ...
  'notes', ['T = crop_32x32 . asm_propagate(z) . embed_256x256. Eigenvalues ' ...
            'of T^dag T are per-mode power throughput in [0,1]. ' ...
            'N_F_half uses a = half-aperture = 85.71 mm; N_F_full = D^2/(lambda z) ' ...
            'is the convention used by train/physics.py::aperture_analysis and is ' ...
            'reported in data.csv for cross-check. The 1-D heuristic 2*N_F and its ' ...
            'naive square are plotted as separate labelled series and are NOT ' ...
            'claimed to give the 2-D count. Full per-mode spectra are in ' ...
            'data_spectra.csv; the orthonormal mode basis is in mode_basis.mat ' ...
            '(consumed by X2 and X3).']);

raw = struct('lambda_all', lam_all, 'z_list', z_list, 'eps_list', eps_list, ...
             'V_all', {V_all}, 'GRID', GRID, 'seed', seed);
v3_write_outputs('X1_mode_basis', summary, data, raw);
fprintf('[X1] done in %.1f s\n', runtime);
end
