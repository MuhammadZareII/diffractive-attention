function results = run_X2_cross_frequency(seed)
% RUN_X2_CROSS_FREQUENCY  X2 -- Cross-frequency operator drift and predistortion.
%
%   results = run_X2_cross_frequency()
%
% DECISIVE EXPERIMENT. A fixed mask stack is not the same operator at every
% comb line. This measures how much it drifts, splits the drift into the parts
% a coherent receiver removes for free and the part that is fundamentally
% harmful, and tests whether a per-frequency input predistortion removes the
% remainder at tolerable noise cost.
%
% Realised operator  A(f) = U(f) M(f):
%   U(f) -- free-space propagation at wavelength c/f (engine `asm_propagate`)
%   M(f) -- the mask stack's own frequency response. Three models, reported
%           as SEPARATE curves because conflating them is the whole point:
%     (a) 'prop_only'  M frequency-independent          -- optimistic bound
%     (b) 'path_delay' phi(f) = phi(f_c) * f/f_c        -- physically standard
%     (c) 'resonant'   single-pole meta-atom,
%                      phi(f) = -2 atan(2Q (f - f0)/f0), f0 tuned per cell so
%                      phi(f_c) equals the design phase. Q = 20, all-pass
%                      (|t| = 1). IDEALISATION: a real resonant cell also has
%                      an amplitude dip near resonance; this model keeps the
%                      phase dispersion and drops the amplitude dispersion, so
%                      it is a LOWER bound on resonant-cell drift.
%
% A(f) is expressed r x r by launching the r X1 modes and projecting the
% output onto the SAME (frequency-independent) mode basis -- a fixed receiver
% mode filter, which is what real hardware has.
%
% Drift decomposition of G = A(f)^H A(f_c):
%   global phase   -- removed by any coherent receiver's per-pair calibration
%   per-mode phase -- likewise removed by calibration
%   sv spread      -- removed by rescaling, at a noise cost
%   off-diagonal   -- THE harmful term; nothing removes it
%
% Outputs: v3_results/X2_cross_frequency/

t_start = tic;
cfg = v3_config();
if nargin < 1 || isempty(seed), seed = cfg.seed_default; end
addpath(cfg.room_editor, cfg.exp_root);

r         = 32;
GRID      = 128;
Q_RES     = 20;                                  % resonant-cell quality factor
frac_bw   = [0, 0.001, 0.003, 0.01, 0.03, 0.06]; % Delta f / f_c
n_lines   = 5;
K_list    = [5, 3];
L_mm      = cfg.L_mm;
disp_models = {'prop_only', 'path_delay', 'resonant'};
families    = {'trained', 'random', 'flat'};
c_mm_s      = 3e8 * 1e3;                          % mm/s
fc_Hz       = cfg.fc_GHz * 1e9;

rows = {};
raw  = struct();

for iK = 1:numel(K_list)
    K = K_list(iK);
    z_op = K * L_mm;

    fprintf('[X2] K=%d  z_op=%g mm  building r=%d mode basis...\n', K, z_op, r);
    V = v3_mode_basis(z_op, r);              % (1024 x r), from X1's construction

    % ── mask families ───────────────────────────────────────────────────
    theta_sets = struct();
    exp_f = fullfile(cfg.room_editor, 'exports', ...
                     sprintf('FullD2NN-K%dL40-AoA-chamber_fixed-Ap32.mat', K));
    if exist(exp_f, 'file')
        d = load(exp_f);
        th = zeros(cfg.N_ap, cfg.N_ap, K);
        for k = 1:K, th(:, :, k) = double(d.(sprintf('theta_%d', k))); end
        theta_sets.trained = th;
    else
        error('X2:missing_checkpoint', 'No trained export for K=%d at %s', K, exp_f);
    end
    rs = RandStream('mt19937ar', 'Seed', seed + K);
    theta_sets.random = rand(rs, cfg.N_ap, cfg.N_ap, K) * 2 * pi - pi;   % wrapped to (-pi,pi)
    theta_sets.flat   = zeros(cfg.N_ap, cfg.N_ap, K);

    for ifam = 1:numel(families)
        fam    = families{ifam};
        thetas = theta_sets.(fam);
        th_std = std(thetas(:));
        th_ptp = max(thetas(:)) - min(thetas(:));

        % Resonant model: per-cell resonance frequency reproducing the design
        % phase at f_c.  phi = -2 atan(2Q (fc-f0)/f0)  =>  f0 = 2Q fc/(u + 2Q),
        % u = tan(-phi/2).  Clamp |phi| < 0.99*pi so u stays finite.
        th_cl = max(min(thetas, 0.99*pi), -0.99*pi);
        u     = tan(-th_cl / 2);
        f0    = 2 * Q_RES * fc_Hz ./ (u + 2 * Q_RES);

        for idm = 1:numel(disp_models)
            dm = disp_models{idm};

            % ── reference operator at f_c ───────────────────────────────
            A_ref = build_A(fc_Hz);

            for ib = 1:numel(frac_bw)
                bw = frac_bw(ib);
                if bw == 0
                    f_lines = fc_Hz;
                else
                    f_lines = fc_Hz * (1 + linspace(-bw/2, bw/2, n_lines));
                end

                % worst line over the comb, and its full metric set
                worst = struct('offdiag_dB', -Inf);
                for il = 1:numel(f_lines)
                    f = f_lines(il);
                    A = build_A(f);
                    m0 = drift_metrics(A, A_ref);

                    % ── predistortion: C = argmin ||A C - A_ref||_F ─────
                    % NOTE. A(f) here is square (r x r) and well conditioned,
                    % so the unconstrained solution is EXACT and its residual
                    % is machine epsilon for every configuration -- that
                    % number carries no information. The real cost of
                    % predistortion is therefore not residual error but
                    % (i) noise amplification / gain spread, and (ii) the r^2
                    % complex coefficients per comb line it must store.
                    % We additionally report the residual of the cheap
                    % PRACTICAL alternative -- a per-mode diagonal C, which is
                    % what a real calibration would actually apply (r
                    % coefficients, not r^2).
                    C     = A \ A_ref;                       % least squares
                    resid = norm(A*C - A_ref, 'fro') / norm(A_ref, 'fro');
                    m1    = drift_metrics(A*C, A_ref);
                    sC    = svd(C);

                    % best diagonal C: per-column least squares scalar
                    dC = sum(conj(A) .* A_ref, 1) ./ max(sum(abs(A).^2, 1), eps);
                    resid_diag = norm(A*diag(dC) - A_ref, 'fro') / norm(A_ref, 'fro');
                    m2 = drift_metrics(A*diag(dC), A_ref);
                    % Noise amplification: at f = f_c the exact solution is
                    % C = I with ||I||_F = sqrt(r), so ||C||_F/sqrt(r) is the
                    % factor by which input-referred noise power grows.
                    noise_amp_dB = 20 * log10(norm(C, 'fro') / sqrt(r));

                    if m0.offdiag_dB > worst.offdiag_dB
                        worst = m0;
                        worst.f_Hz            = f;
                        worst.resid_post      = resid;
                        worst.offdiag_post_dB = m1.offdiag_dB;
                        worst.gphase_post_dB  = m1.gphase_dB;
                        worst.mphase_post_dB  = m1.mphase_dB;
                        worst.svspread_post_dB= m1.svspread_dB;
                        worst.cond_A          = cond(A);
                        worst.gain_spread     = sC(1) / max(sC(end), eps);
                        worst.coef_dyn_range  = max(abs(C(:))) / max(min(abs(C(:))), eps);
                        worst.noise_amp_dB    = noise_amp_dB;
                        worst.resid_diag      = resid_diag;
                        worst.offdiag_diagC_dB = m2.offdiag_dB;
                    end
                end

                rows{end+1} = table(string("X2"), K, string(fam), string(dm), ...
                    bw*100, r, th_std, th_ptp, ...
                    worst.gphase_dB, worst.mphase_dB, worst.svspread_dB, worst.offdiag_dB, ...
                    worst.gphase_post_dB, worst.mphase_post_dB, worst.svspread_post_dB, ...
                    worst.offdiag_post_dB, worst.resid_post, worst.cond_A, ...
                    worst.gain_spread, worst.coef_dyn_range, worst.noise_amp_dB, ...
                    worst.global_phase_rad, worst.per_mode_phase_std_rad, ...
                    worst.resid_diag, worst.offdiag_diagC_dB, ...
                    'VariableNames', {'experiment','K','mask_family','dispersion_model', ...
                     'frac_bw_pct','r','mask_phase_std_rad','mask_phase_ptp_rad', ...
                     'global_phase_dB','per_mode_phase_dB','sv_spread_dB','offdiag_mixing_dB', ...
                     'global_phase_post_dB','per_mode_phase_post_dB','sv_spread_post_dB', ...
                     'offdiag_mixing_post_dB','predistort_residual','cond_A', ...
                     'gain_spread','coef_dynamic_range','noise_amplification_dB', ...
                     'global_phase_rad','per_mode_phase_std_rad','predistort_residual_diagC', ...
                     'offdiag_mixing_diagC_dB'}); %#ok<AGROW>

                fprintf(['[X2] K=%d %-8s %-11s bw=%4.2f%%  offdiag=%8.2f dB  ' ...
                         'svspread=%6.2f dB  diagC_resid=%.3e  noiseamp=%5.2f dB\n'], ...
                        K, fam, dm, bw*100, worst.offdiag_dB, worst.svspread_dB, ...
                        worst.resid_diag, worst.noise_amp_dB);
            end
        end
    end
end

data = vertcat(rows{:});
out_dir = fullfile(cfg.results_root, 'X2_cross_frequency');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% ── figures ─────────────────────────────────────────────────────────────
comps = {'global_phase_dB','per_mode_phase_dB','sv_spread_dB','offdiag_mixing_dB'};
titles = {'global phase','per-mode phase','singular-value spread','off-diagonal mixing'};
fh = figure('Position', [80 80 1080 780]);
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for ic = 1:4
    nexttile; hold on; grid on;
    for ifam = 1:numel(families)
        for idm = 1:numel(disp_models)
            sel = data.K == 5 & data.mask_family == families{ifam} & ...
                  data.dispersion_model == disp_models{idm};
            if ~any(sel), continue; end
            sub = sortrows(data(sel, :), 'frac_bw_pct');
            plot(sub.frac_bw_pct, sub.(comps{ic}), '-o', 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('%s / %s', families{ifam}, disp_models{idm}));
        end
    end
    xlabel('fractional bandwidth \Deltaf/f_c  [%]'); ylabel([titles{ic} '  [dB]']);
    title(titles{ic});
    if ic == 4
        sel = data.K == 5 & data.mask_family == "trained" & data.dispersion_model == "path_delay";
        sub = sortrows(data(sel, :), 'frac_bw_pct');
        plot(sub.frac_bw_pct, sub.offdiag_mixing_post_dB, 'k--s', 'LineWidth', 1.8, ...
             'DisplayName', 'trained/path\_delay AFTER predistortion');
        yline(-30, 'r:', '-30 dB');
    end
end
lg = legend('Location', 'southoutside', 'NumColumns', 3); lg.Layout.Tile = 'south';
title(tl, 'X2: cross-frequency operator drift, K = 5, L = 40 mm, r = 32');
v3_savefig(fh, out_dir, 'drift_components');

fh = figure('Position', [80 80 900 420]);
subplot(1,2,1); hold on; grid on;
for ifam = 1:numel(families)
    sel = data.K == 5 & data.mask_family == families{ifam} & data.dispersion_model == "path_delay";
    sub = sortrows(data(sel, :), 'frac_bw_pct');
    semilogy(sub.frac_bw_pct, max(sub.predistort_residual_diagC, 1e-18), '-o', 'LineWidth', 1.4);
end
set(gca, 'YScale', 'log');
xlabel('\Deltaf/f_c  [%]'); ylabel('||A C_{diag} - A_{ref}||_F / ||A_{ref}||_F');
title({'residual of the PRACTICAL diagonal predistorter (path\_delay)', ...
       '(full r\times r C is exact: residual = machine \epsilon)'});
legend(families, 'Location', 'best');
subplot(1,2,2); hold on; grid on;
for ifam = 1:numel(families)
    sel = data.K == 5 & data.mask_family == families{ifam} & data.dispersion_model == "path_delay";
    sub = sortrows(data(sel, :), 'frac_bw_pct');
    plot(sub.frac_bw_pct, sub.noise_amplification_dB, '-o', 'LineWidth', 1.4);
end
xlabel('\Deltaf/f_c  [%]'); ylabel('noise amplification [dB]');
title('predistortion noise cost'); legend(families, 'Location', 'best');
v3_savefig(fh, out_dir, 'predistortion');

runtime = toc(t_start);

% ── headline scalars ────────────────────────────────────────────────────
hl = struct();
for idm = 1:numel(disp_models)
    for ifam = 1:numel(families)
        sel = data.K == 5 & data.mask_family == families{ifam} & ...
              data.dispersion_model == disp_models{idm} & abs(data.frac_bw_pct - 3) < 1e-9;
        if any(sel)
            hl.(sprintf('offdiag_dB_at_3pct_K5_%s_%s', families{ifam}, disp_models{idm})) = ...
                data.offdiag_mixing_dB(find(sel, 1));
        end
    end
end
sel = data.K == 5 & data.mask_family == "trained" & data.dispersion_model == "path_delay" & ...
      abs(data.frac_bw_pct - 3) < 1e-9;
hl.predistort_residual_at_3pct_K5_trained_path_delay = data.predistort_residual(find(sel,1));
hl.predistort_residual_diagC_at_3pct_K5_trained_path_delay = data.predistort_residual_diagC(find(sel,1));
hl.noise_amp_dB_at_3pct_K5_trained_path_delay        = data.noise_amplification_dB(find(sel,1));
hl.offdiag_post_dB_at_3pct_K5_trained_path_delay     = data.offdiag_mixing_post_dB(find(sel,1));
hl.sv_spread_dB_at_3pct_K5_trained_path_delay        = data.sv_spread_dB(find(sel,1));
% worst case anywhere in the sweep at 3% and 6% -- the number that decides X2
for bwv = [3, 6]
    s6 = data.frac_bw_pct == bwv;
    hl.(sprintf('worst_offdiag_dB_at_%dpct_any_config', bwv)) = max(data.offdiag_mixing_dB(s6));
    hl.(sprintf('worst_noise_amp_dB_at_%dpct_any_config', bwv)) = max(data.noise_amplification_dB(s6));
end

summary = struct( ...
  'experiment', 'X2_cross_frequency', ...
  'status', 'ran', ...
  'config', struct('lambda_mm', cfg.lambda_mm, 'dx_mm', cfg.dx_mm, 'fc_GHz', cfg.fc_GHz, ...
                   'K_list', K_list, 'L_mm', L_mm, 'r', r, 'embedding_grid', GRID, ...
                   'frac_bw', frac_bw, 'n_comb_lines', n_lines, ...
                   'dispersion_models', {disp_models}, 'mask_families', {families}, ...
                   'Q_resonant', Q_RES, 'seed', seed), ...
  'results', hl, ...
  'units', struct('offdiag_dB', 'dB', 'predistort_residual', 'dimensionless (relative Frobenius)', ...
                  'noise_amplification_dB', 'dB', 'gain_spread', 'dimensionless'), ...
  'runtime_s', runtime, ...
  'notes', ['A(f) = U(f) M(f), r x r, obtained by launching the r X1 modes and ' ...
            'projecting onto the same frequency-independent mode basis. ' ...
            'Reported value per bandwidth is the WORST comb line. ' ...
            'METRIC: G = A_ref \ A(f) (pseudo-inverse), which is exactly I at ' ...
            'zero bandwidth so the four components measure DRIFT ALONE. Reading ' ...
            'the prompt''s A(f)^dag A(g) as a conjugate transpose instead gives ' ...
            'a quantity dominated by the stack''s intrinsic mode mixing (~-2.4 dB ' ...
            'off-diagonal even at zero bandwidth) and blind to frequency -- see ' ...
            'drift_metrics() for the full argument. ' ...
            'Only offdiag_mixing_dB is fundamentally harmful; global and per-mode ' ...
            'phase are removed by the per-pair calibration a coherent receiver ' ...
            'already needs, sv_spread by rescaling at a noise cost. ' ...
            'PREDISTORTION: A(f) is square and well conditioned, so the ' ...
            'unconstrained r x r C is EXACT (predistort_residual = machine eps ' ...
            'everywhere); that column is retained only to document the fact. The ' ...
            'informative quantities are noise_amplification_dB, gain_spread, and ' ...
            'predistort_residual_diagC -- the residual left by the cheap per-mode ' ...
            'diagonal calibration a real system would apply (r coefficients per ' ...
            'comb line instead of r^2). ' ...
            'Resonant model is phase-only (all-pass, Q=20) and therefore a LOWER ' ...
            'bound on true resonant-cell drift.']);

raw.data = data;
v3_write_outputs('X2_cross_frequency', summary, data, raw);
results = hl;
fprintf('[X2] done in %.1f s\n', runtime);

% ── nested helpers ──────────────────────────────────────────────────────
    function A = build_A(f_Hz)
        lam_f = c_mm_s / f_Hz;
        switch dm
            case 'prop_only'
                ps = ones(cfg.N_ap, cfg.N_ap, K);
            case 'path_delay'
                ps = ones(cfg.N_ap, cfg.N_ap, K) * (f_Hz / fc_Hz);
            case 'resonant'
                % realised phase at f from the tuned single-pole response,
                % expressed as a multiplier on the design phase
                phi_f = -2 * atan(2 * Q_RES * (f_Hz - f0) ./ f0);
                ps = phi_f ./ th_cl;
                ps(abs(th_cl) < 1e-12) = 1;      % flat cells: no phase to scale
            otherwise
                error('unknown dispersion model');
        end
        A = complex(zeros(r, r));
        for jm = 1:r
            Ein = reshape(V(:, jm), cfg.N_ap, cfg.N_ap);
            Eo  = v3_stack_forward(Ein, thetas, ps, L_mm, cfg.dx_mm, lam_f, GRID);
            A(:, jm) = V' * Eo(:);
        end
    end
end


function m = drift_metrics(A, A_ref)
% Decompose the frequency drift of A relative to the reference operator.
%
% METRIC DEFINITION -- read this before comparing against the prompt.
% The prompt writes G = A(f)^dag A(g). Taken as a conjugate transpose that
% quantity is NOT a drift measure: at f = g it reduces to A^H A, which for a
% diffractive stack is strongly non-diagonal simply because the r launch modes
% are not eigenvectors of the stack. Measured that way every configuration
% reports ~-2.4 dB of "off-diagonal mixing" at ZERO bandwidth, i.e. the metric
% is dominated by the operator's intrinsic mode mixing and is blind to
% frequency.
%
% We therefore read ^dag as the PSEUDO-INVERSE, i.e.
%       G = A_ref^+ A(f)
% which is exactly the identity when f = f_c and so measures drift ALONE.
% This is also the reading consistent with the predistortion step, which asks
% for the C that maps A(f) back onto A(f_c).
G = A_ref \ A;
r = size(G, 1);

% 1. global phase -- removed by a coherent receiver's per-pair calibration
th_g = angle(trace(G) / r);
m.global_phase_rad = th_g;
m.gphase_dB = 20 * log10(max(abs(th_g), 1e-18));

% 2. per-mode (diagonal) phase spread, after removing the global phase
%    -- also removed by that same calibration
th_m = angle(diag(G) * exp(-1j * th_g));
m.per_mode_phase_std_rad = std(th_m);
m.mphase_dB = 20 * log10(max(std(th_m), 1e-18));

% 3. singular-value spread -- removed by rescaling, at a noise cost.
%    0 dB when G is unitary-diagonal.
s = svd(G);
m.svspread_dB = 20 * log10(s(1) / max(s(end), 1e-30));

% 4. off-diagonal mixing, relative Frobenius -- THE harmful term.
%    -Inf dB when G is diagonal, i.e. no mode crosstalk induced by the
%    frequency offset.
Delta = G - diag(diag(G));
m.offdiag_dB = 20 * log10(max(norm(Delta, 'fro'), 1e-30) / max(norm(G, 'fro'), 1e-30));
end
