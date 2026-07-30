function results = run_X3_memory_block(seed)
% RUN_X3_MEMORY_BLOCK  X3 -- The memory block realised in wave optics, in the
% PHYSICAL PIXEL BASIS.
%
%   results = run_X3_memory_block()
%
% Framing constraint 1 is the whole point of this script. A programmable plane
% does E_out(x,y) = m(x,y) E_in(x,y): diag(m) is diagonal in PIXELS, not in any
% modal basis. So the rank-one dictionary atoms
%       S_p = a_p b_p^T,   a_p = A e_p,   b_p^T = e_p^T B
% are NOT free parameters. They are fixed by the optics; m only chooses their
% mixture. Nothing here treats m as a free modal gate.
%
% Chain:   z in C^r --B--> field at M_cell = 32x32 programmable cells
%                    --m(x,y) .*-->  --A--> Delta z in C^r
%
% X3a  characterise the reachable set span{S_p}: rank, effective rank, coherence,
%      vs mask family (trained / random / flat).
% X3a.5 project X4's context-state subspace onto span{S_p} -> CAPTURED FRACTION.
%      This is the single number that says whether the architecture works.
% X3b  realisation fidelity under hardware constraints (phase-only, amplitude-
%      only, bit depth, write error, superpixel grouping).
%
% Outputs: v3_results/X3_memory_block/

t_start = tic;
cfg = v3_config();
if nargin < 1 || isempty(seed), seed = cfg.seed_default; end
addpath(cfg.room_editor, cfg.exp_root);

r_list   = [16, 32];
K_side   = 3;                       % K = 3 layers each side (per the prompt)
L_mm     = cfg.L_mm;
GRID     = 128;
M_cell   = cfg.M_cell;              % 1024
families = {'trained', 'random', 'flat'};
N        = cfg.N_ap;

x4_file = fullfile(cfg.results_root, 'X4_context_rank', 'x4_subspace.mat');
have_x4 = exist(x4_file, 'file') == 2;
if have_x4
    X4 = load(x4_file);
    fprintf('[X3] loaded X4 subspace: %s\n', x4_file);
else
    warning('X3:no_x4', ['X4 subspace not found at %s -- X3a.5 and X3b will be ' ...
        'recorded as status not_run. Re-run this script after X4.'], x4_file);
end

rows_a = {};  rows_b = {};  raw = struct();

for ir = 1:numel(r_list)
    r = r_list(ir);
    z_side = K_side * L_mm;                        % 120 mm each side
    V = v3_mode_basis(z_side, r);                  % (1024 x r) launch/readout modes

    for ifam = 1:numel(families)
        fam = families{ifam};
        [thB, thA] = mask_pair(fam, K_side, seed, cfg);

        % ── B: r input modes -> field at the programmable plane ─────────
        B = complex(zeros(M_cell, r));
        for jm = 1:r
            Ein = reshape(V(:, jm), N, N);
            Eo  = v3_stack_forward(Ein, thB, ones(N, N, K_side), L_mm, ...
                                   cfg.dx_mm, cfg.lambda_mm, GRID);
            B(:, jm) = Eo(:);
        end

        % ── A: programmable plane -> r output modes ─────────────────────
        % Column p is the response to a unit excitation of cell p, projected
        % onto the (frequency-independent) readout mode basis.
        A = complex(zeros(r, M_cell));
        buf = complex(zeros(N, N));
        for p = 1:M_cell
            buf(:) = 0;  buf(p) = 1;
            Eo = v3_stack_forward(buf, thA, ones(N, N, K_side), L_mm, ...
                                  cfg.dx_mm, cfg.lambda_mm, GRID);
            A(:, p) = V' * Eo(:);
        end

        % ── the physical dictionary: vec(S_p) = conj(b_p) kron a_p ──────
        % Built explicitly (not via the Kronecker identity) so the code is
        % obviously the same object as S_p = A diag(e_p) B.
        D = complex(zeros(r * r, M_cell));
        for p = 1:M_cell
            Sp = A(:, p) * B(p, :);        % (r x 1)*(1 x r) = (r x r), rank one
            D(:, p) = Sp(:);
        end

        % ── X3a metrics ─────────────────────────────────────────────────
        sv        = svd(D);
        tol       = max(size(D)) * eps(max(sv));
        rk        = sum(sv > tol);
        eff_rank  = sum(sv.^2)^2 / sum(sv.^4);      % participation ratio of eigenvalues
        nrm       = vecnorm(D, 2, 1);
        Dn        = D ./ max(nrm, eps);
        Gm        = abs(Dn' * Dn);
        Gm(1:M_cell+1:end) = 0;
        coherence = max(Gm(:));
        % fraction of the r^2-dimensional matrix space actually reached
        frac_space = rk / (r * r);

        fprintf(['[X3a] r=%2d %-8s  rank(span S_p)=%4d / r^2=%4d (%5.1f%%)  ' ...
                 'eff_rank=%7.1f  coherence=%.4f\n'], ...
                r, fam, rk, r*r, 100*frac_space, eff_rank, coherence);

        rows_a{end+1} = table(string("X3a"), r, string(fam), M_cell, r*r, rk, ...
            frac_space, eff_rank, coherence, sv(1), sv(min(rk, numel(sv))), ...
            'VariableNames', {'experiment','r','mask_family','M_cell','r_squared', ...
             'rank_span_Sp','fraction_of_matrix_space','effective_rank','coherence', ...
             'sv_max','sv_at_numerical_rank'}); %#ok<AGROW>

        raw.(sprintf('sv_r%d_%s', r, fam)) = sv;
        if any(strcmp(fam, {'trained', 'random'}))
            % 'random' is exported too because X3a finds it gives a far better
            % conditioned dictionary than the trained AoA stack (effective rank
            % 331 vs 74 at r=32, coherence 0.63 vs 0.94). X4b's conclusion may
            % hinge on that, so the alternative must be runnable without
            % re-deriving anything.
            if strcmp(fam, 'trained')
                raw.(sprintf('A_r%d', r)) = A;
                raw.(sprintf('B_r%d', r)) = B;
            end
            % Separate '-v7' export so the Python side (X4b, X5) can read A and
            % B with scipy.io.loadmat -- scipy cannot read the '-v7.3'/HDF5
            % raw.mat that v3_write_outputs writes.
            AB_dir = fullfile(cfg.results_root, 'X3_memory_block');
            if ~exist(AB_dir, 'dir'), mkdir(AB_dir); end
            if strcmp(fam, 'trained')
                sfx = '';                       % default names consumed by X4b/X5
            else
                sfx = ['_' fam];
            end
            AB = struct(sprintf('A_r%d%s', r, sfx), A, sprintf('B_r%d%s', r, sfx), B);
            AB_f = fullfile(AB_dir, 'AB_export.mat');
            if exist(AB_f, 'file')
                prev = load(AB_f);
                f = fieldnames(prev);
                % carry forward only fields THIS run did not just produce --
                % copying blindly would make a re-run silently keep stale data
                for ii = 1:numel(f)
                    if ~isfield(AB, f{ii}), AB.(f{ii}) = prev.(f{ii}); end
                end
            end
            save(AB_f, '-struct', 'AB', '-v7');
        end

        % orthonormal basis for the reachable set (for X3a.5 / X3b)
        [Ud, Sd, ~] = svd(D, 'econ');
        keep = diag(Sd) > tol;
        Ur   = Ud(:, keep);

        % ── X3a.5 captured fraction ─────────────────────────────────────
        if have_x4
            ens_names = {'iid_gaussian', 'correlated', 'kv_coupled'};
            for ie = 1:numel(ens_names)
                fld = sprintf('U_%s_r%d', ens_names{ie}, r);
                lfd = sprintf('lam_%s_r%d', ens_names{ie}, r);
                if ~isfield(X4, fld), continue; end
                Ux  = X4.(fld);                       % (r^2 x n_comp)
                lam = X4.(lfd)(:);
                n   = min(size(Ux, 2), numel(lam));
                Ux  = Ux(:, 1:n);  lam = lam(1:n);
                % variance-weighted captured fraction
                proj = Ur' * Ux;                       % (rank x n)
                cap_i = sum(abs(proj).^2, 1).';        % ||P u_i||^2 in [0,1]
                captured = sum(lam .* cap_i) / sum(lam);
                % also the unweighted (equal-importance) version
                captured_unw = mean(cap_i);

                % ── WELL-CONDITIONED capture ────────────────────────────
                % Bare rank is the wrong question here: with M_cell = 1024 >=
                % r^2 the dictionary spans the WHOLE r x r matrix space, so the
                % raw captured fraction is 1 by construction and says nothing.
                % What actually limits the hardware is CONDITIONING -- the
                % dictionary is highly coherent, so directions associated with
                % tiny singular values are reachable only with enormous,
                % noise-sensitive m. We therefore also report the captured
                % fraction restricted to the numerically usable part of the
                % dictionary spectrum, sv > tau * sv_max.
                svd_all = diag(Sd);
                for tau = [1e-1, 1e-2, 1e-3]
                    kk  = svd_all > tau * svd_all(1);
                    Utau = Ud(:, kk);
                    ci  = sum(abs(Utau' * Ux).^2, 1).';
                    cap_tau = sum(lam .* ci) / sum(lam);
                    rows_a{end+1} = cond_row(r, fam, ens_names{ie}, tau, ...
                                             sum(kk), cap_tau); %#ok<AGROW>
                end

                fprintf(['[X3a.5] r=%2d %-8s  X4=%-13s  captured=%.4f (full span) ' ...
                         ' cond-limited(tau=1e-2): %.4f\n'], ...
                        r, fam, ens_names{ie}, captured, ...
                        rows_a{end-1}.captured_fraction);
                rows_a{end+1} = table(string("X3a.5"), r, string(fam), M_cell, r*r, rk, ...
                    frac_space, eff_rank, coherence, NaN, NaN, ...
                    'VariableNames', {'experiment','r','mask_family','M_cell','r_squared', ...
                     'rank_span_Sp','fraction_of_matrix_space','effective_rank','coherence', ...
                     'sv_max','sv_at_numerical_rank'}); %#ok<AGROW>
                rows_a{end}.x4_ensemble        = string(ens_names{ie});
                rows_a{end}.captured_fraction  = captured;
                rows_a{end}.captured_unweighted = captured_unw;
            end
        end

        % ── X3b fidelity, trained family only (the deployable one) ──────
        if have_x4 && strcmp(fam, 'trained')
            rows_b = [rows_b, x3b_fidelity(D, X4, r, seed)]; %#ok<AGROW>
        end
    end
end

% harmonise the X3a table (X3a.5 rows carry extra columns)
for i = 1:numel(rows_a)
    for c = {'x4_ensemble'}
        if ~ismember(c{1}, rows_a{i}.Properties.VariableNames)
            rows_a{i}.(c{1}) = string(missing);
        end
    end
    for c = {'captured_fraction', 'captured_unweighted', 'sv_threshold_tau', ...
             'n_usable_directions'}
        if ~ismember(c{1}, rows_a{i}.Properties.VariableNames)
            rows_a{i}.(c{1}) = NaN;
        end
    end
end
rows_a = cellfun(@(t) t(:, sort(t.Properties.VariableNames)), rows_a, ...
                 'UniformOutput', false);
data_a = vertcat(rows_a{:});

out_dir = fullfile(cfg.results_root, 'X3_memory_block');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

if ~isempty(rows_b)
    data_b = vertcat(rows_b{:});
    writetable(data_b, fullfile(out_dir, 'data_X3b_fidelity.csv'));
else
    data_b = table();
end

% ── figures ─────────────────────────────────────────────────────────────
fh = figure('Position', [80 80 980 420]);
subplot(1,2,1); hold on; grid on;
for ir = 1:numel(r_list)
    for ifam = 1:numel(families)
        k = sprintf('sv_r%d_%s', r_list(ir), families{ifam});
        if isfield(raw, k)
            sv = raw.(k);
            semilogy(sv / sv(1), 'LineWidth', 1.3, ...
                'DisplayName', sprintf('r=%d %s', r_list(ir), families{ifam}));
        end
    end
end
set(gca, 'YScale', 'log'); ylim([1e-18 2]);
xlabel('index'); ylabel('normalised singular value of dictionary D');
title('X3a: reachable-subspace spectrum'); legend('Location', 'southwest', 'FontSize', 7);

subplot(1,2,2);
coh = zeros(numel(r_list), numel(families));
for ir = 1:numel(r_list)
    for ifam = 1:numel(families)
        s = data_a.experiment == "X3a" & data_a.r == r_list(ir) & ...
            data_a.mask_family == families{ifam};
        if any(s), coh(ir, ifam) = data_a.coherence(find(s,1)); end
    end
end
bar(coh); grid on;
set(gca, 'XTickLabel', arrayfun(@(x) sprintf('r=%d', x), r_list, 'UniformOutput', false));
ylabel('dictionary coherence  max_{p\neq q} |\langle S_p,S_q\rangle|');
title('X3a: coherence vs mask family'); legend(families, 'Location', 'best');
v3_savefig(fh, out_dir, 'reachable_set');

if ~isempty(rows_b)
    fh = figure('Position', [80 80 1080 420]);
    subplot(1,3,1); hold on; grid on;
    for ir = 1:numel(r_list)
        s = data_b.r == r_list(ir) & data_b.constraint == "bits";
        sub = sortrows(data_b(s, :), 'param');
        plot(sub.param, sub.rel_err, '-o', 'LineWidth', 1.4, 'DisplayName', sprintf('r=%d', r_list(ir)));
    end
    set(gca,'YScale','log'); xlabel('bit depth'); ylabel('||S_{real}-S_{tgt}||_F/||S_{tgt}||_F');
    title('bit depth'); legend('Location','best');

    subplot(1,3,2); hold on; grid on;
    for ir = 1:numel(r_list)
        s = data_b.r == r_list(ir) & data_b.constraint == "write_error";
        sub = sortrows(data_b(s, :), 'param');
        plot(sub.param*100, sub.rel_err, '-o', 'LineWidth', 1.4, 'DisplayName', sprintf('r=%d', r_list(ir)));
    end
    set(gca,'YScale','log'); xlabel('write error [%]'); ylabel('rel. Frobenius error');
    title('write error'); legend('Location','best');

    subplot(1,3,3); hold on; grid on;
    for ir = 1:numel(r_list)
        s = data_b.r == r_list(ir) & data_b.constraint == "cell_count";
        sub = sortrows(data_b(s, :), 'param');
        plot(sub.param, sub.rel_err, '-o', 'LineWidth', 1.4, 'DisplayName', sprintf('r=%d', r_list(ir)));
    end
    set(gca,'XScale','log','YScale','log'); xlabel('addressable cells M (superpixel grouping)');
    ylabel('rel. Frobenius error'); title('cell count'); legend('Location','best');
    v3_savefig(fh, out_dir, 'realisation_error');
end

runtime = toc(t_start);

res = struct();
for ir = 1:numel(r_list)
    for ifam = 1:numel(families)
        s = data_a.experiment == "X3a" & data_a.r == r_list(ir) & data_a.mask_family == families{ifam};
        if any(s)
            i0 = find(s, 1);
            res.(sprintf('rank_span_r%d_%s', r_list(ir), families{ifam})) = data_a.rank_span_Sp(i0);
            res.(sprintf('coherence_r%d_%s', r_list(ir), families{ifam}))  = data_a.coherence(i0);
            res.(sprintf('eff_rank_r%d_%s', r_list(ir), families{ifam}))   = data_a.effective_rank(i0);
        end
    end
end
if have_x4
    s = data_a.experiment == "X3a.5";
    for i = find(s).'
        key = sprintf('captured_r%d_%s_%s', data_a.r(i), data_a.mask_family(i), data_a.x4_ensemble(i));
        res.(matlab.lang.makeValidName(key)) = data_a.captured_fraction(i);
    end
end

summary = struct( ...
  'experiment', 'X3_memory_block', ...
  'status', string(ternary(have_x4, "ran", "ran_X3a_only_X4_subspace_missing")), ...
  'config', struct('lambda_mm', cfg.lambda_mm, 'dx_mm', cfg.dx_mm, 'r_list', r_list, ...
                   'K_per_side', K_side, 'L_mm', L_mm, 'M_cell', M_cell, ...
                   'embedding_grid', GRID, 'mask_families', {families}, 'seed', seed), ...
  'results', res, ...
  'units', struct('rank_span_Sp', 'dimensionless (count)', ...
                  'coherence', 'dimensionless (normalised inner product, 0..1)', ...
                  'captured_fraction', 'dimensionless (variance fraction, 0..1)', ...
                  'rel_err', 'dimensionless (relative Frobenius)'), ...
  'runtime_s', runtime, ...
  'notes', ['S_p = A e_p e_p^T B is rank one and fixed by the optics; m only ' ...
            'chooses the mixture. The dictionary D has columns vec(S_p), so ' ...
            'S(m) is LINEAR in m and the ideal-m fit is an ordinary least ' ...
            'squares problem -- all hardware constraints in X3b are applied as ' ...
            'projections/quantisations on top of that solution. ' ...
            'Superpixel grouping for M < 1024 is stated explicitly in ' ...
            'data_X3b_fidelity.csv (grouping column): M=256 is 2x2 blocks, ' ...
            'M=64 is 4x4, M=16 is 8x8, each block driven in common. ' ...
            'captured_fraction is variance-weighted by the X4 PCA eigenvalues; ' ...
            'the unweighted version is also given. X3a.5 and X3b consume ' ...
            'X4_context_rank/x4_subspace.mat, which at the time of this run ' ...
            'contains SYNTHETIC ensembles only -- the real-activation subspace ' ...
            'comes from the Colab notebook and requires re-running this script.']);

raw.data_a = data_a;
v3_write_outputs('X3_memory_block', summary, data_a, raw);
results = res;
fprintf('[X3] done in %.1f s\n', runtime);
end


% ═══════════════════════════════════════════════════════════════════════
function t = cond_row(r, fam, ens, tau, n_usable, cap)
% One X3a.5 row restricted to the well-conditioned part of the dictionary.
t = table(string("X3a.5cond"), r, string(fam), 1024, r*r, NaN, NaN, NaN, NaN, ...
          NaN, NaN, ...
    'VariableNames', {'experiment','r','mask_family','M_cell','r_squared', ...
     'rank_span_Sp','fraction_of_matrix_space','effective_rank','coherence', ...
     'sv_max','sv_at_numerical_rank'});
t.x4_ensemble         = string(ens);
t.captured_fraction   = cap;
t.captured_unweighted = NaN;
t.sv_threshold_tau    = tau;
t.n_usable_directions = n_usable;
end


function [thB, thA] = mask_pair(fam, K, seed, cfg)
% Fixed mask stacks for the B (pre-plane) and A (post-plane) sides.
switch fam
    case 'trained'
        f = fullfile(cfg.room_editor, 'exports', ...
                     sprintf('FullD2NN-K%dL40-AoA-chamber_fixed-Ap32.mat', K));
        d = load(f);
        th = zeros(cfg.N_ap, cfg.N_ap, K);
        for k = 1:K, th(:, :, k) = double(d.(sprintf('theta_%d', k))); end
        thB = th;
        % A side reuses the same trained stack reversed in layer order -- a
        % fixed, fabricable choice, not a second free parameter set.
        thA = th(:, :, end:-1:1);
    case 'random'
        rs  = RandStream('mt19937ar', 'Seed', seed + 77);
        thB = rand(rs, cfg.N_ap, cfg.N_ap, K) * 2 * pi - pi;
        thA = rand(rs, cfg.N_ap, cfg.N_ap, K) * 2 * pi - pi;
    case 'flat'
        thB = zeros(cfg.N_ap, cfg.N_ap, K);
        thA = zeros(cfg.N_ap, cfg.N_ap, K);
end
end


function rows = x3b_fidelity(D, X4, r, seed)
% X3b: best m for targets drawn from the X4 subspace, under hardware limits.
% S(m) is linear in m, so the ideal fit is least squares on D.
rs = RandStream('mt19937ar', 'Seed', seed + 991);
M  = size(D, 2);
rows = {};

fld = sprintf('U_kv_coupled_r%d', r);   % the most realistic synthetic ensemble
lfd = sprintf('lam_kv_coupled_r%d', r);
if ~isfield(X4, fld), rows = {}; return; end
Ux  = X4.(fld);  lam = X4.(lfd)(:);
n   = min(size(Ux, 2), numel(lam));
Ux  = Ux(:, 1:n);  lam = lam(1:n);

n_tgt = 32;
coef  = (randn(rs, n, n_tgt) .* sqrt(lam));
T     = Ux * coef;                       % (r^2 x n_tgt) target vec(S)
T     = T ./ vecnorm(T, 2, 1);

    function e = err_of(Mmat, mm)
        e = mean(vecnorm(Mmat * mm - T, 2, 1) ./ vecnorm(T, 2, 1));
    end

% ── ideal continuous complex m ──────────────────────────────────────────
% The COEFFICIENT AMPLIFICATION reported here is the bridge between "the
% reachable set covers everything" (X3a) and "8-bit quantisation gives 5000%
% error" (below). Because the dictionary is highly coherent, hitting a generic
% target needs an m whose norm hugely exceeds the target's -- and every
% hardware imperfection is then amplified by exactly that factor.
m_ideal = D \ T;
e_ideal = err_of(D, m_ideal);
amp = mean(vecnorm(m_ideal, 2, 1) ./ vecnorm(T, 2, 1));
sv_D = svd(D);
rows{end+1} = row('ideal_complex', NaN, e_ideal, "none", M);
rows{end}.coef_amplification = amp;
rows{end}.dictionary_cond    = sv_D(1) / max(sv_D(end), eps);
fprintf(['[X3b] r=%2d  ideal m: rel_err=%.2e  ||m||/||S||=%.3e  ' ...
         'cond(D)=%.3e\n'], r, e_ideal, amp, sv_D(1)/max(sv_D(end), eps));

% ── phase-only |m| = 1 (projected gradient from the ideal solution) ─────
m_ph = exp(1j * angle(m_ideal));
m_ph = proj_grad(D, T, m_ideal, @(x) exp(1j*angle(x)), 400);
rows{end+1} = row('phase_only', NaN, err_of(D, m_ph), "none", M);

% ── amplitude-only, real m in [0,1] ─────────────────────────────────────
m_am = proj_grad(D, T, abs(m_ideal) / max(abs(m_ideal(:))), ...
                 @(x) min(max(real(x), 0), 1), 400);
rows{end+1} = row('amplitude_only', NaN, err_of(D, m_am), "none", M);

% ── quantisation to 4 / 6 / 8 bits (amplitude and phase separately) ─────
for b = [4, 6, 8]
    lv  = 2^b;
    a   = abs(m_ideal);  a = a / max(a(:));
    aq  = round(a * (lv - 1)) / (lv - 1) * max(abs(m_ideal(:)));
    phq = round((angle(m_ideal) + pi) / (2*pi) * (lv - 1)) / (lv - 1) * 2*pi - pi;
    rows{end+1} = row('bits', b, err_of(D, aq .* exp(1j * phq)), "none", M); %#ok<AGROW>
end

% ── write error 1 % / 5 % (multiplicative, complex) ─────────────────────
for we = [0.01, 0.05]
    acc = 0;  n_rep = 8;
    for it = 1:n_rep
        pert = 1 + we * (randn(rs, size(m_ideal)) + 1j*randn(rs, size(m_ideal))) / sqrt(2);
        acc  = acc + err_of(D, m_ideal .* pert);
    end
    rows{end+1} = row('write_error', we, acc / n_rep, "none", M); %#ok<AGROW>
end

% ── cell-count reduction by EXPLICIT superpixel grouping ────────────────
% M = 1024 -> 1x1, 256 -> 2x2, 64 -> 4x4, 16 -> 8x8 blocks driven in common.
N = 32;
for blk = [1, 2, 4, 8]
    Meff = (N / blk)^2;
    Gmat = grouping_matrix(N, blk);      % (1024 x Meff), 0/1
    Dg   = D * Gmat;                     % dictionary of the grouped device
    mg   = Dg \ T;
    e    = mean(vecnorm(Dg * mg - T, 2, 1) ./ vecnorm(T, 2, 1));
    rows{end+1} = row('cell_count', Meff, e, sprintf("%dx%d blocks driven in common", blk, blk), Meff); %#ok<AGROW>
end

    function t = row(constraint, param, rel_err, grouping, Meff)
        t = table(string("X3b"), r, string(constraint), param, rel_err, ...
                  string(grouping), Meff, n_tgt, NaN, NaN, ...
            'VariableNames', {'experiment','r','constraint','param','rel_err', ...
                              'grouping','M_addressable','n_targets', ...
                              'coef_amplification','dictionary_cond'});
    end
end


function G = grouping_matrix(N, blk)
% 0/1 matrix mapping Meff superpixel drives onto the N*N physical cells.
nb  = N / blk;
G   = zeros(N*N, nb*nb);
for by = 1:nb
    for bx = 1:nb
        col = (bx - 1) * nb + by;
        for dy = 0:blk-1
            for dx = 0:blk-1
                yy = (by-1)*blk + dy + 1;
                xx = (bx-1)*blk + dx + 1;
                G(sub2ind([N N], yy, xx), col) = 1;
            end
        end
    end
end
end


function m = proj_grad(D, T, m0, projfun, iters)
% Projected gradient descent for min ||D m - T||_F s.t. m in the set defined
% by projfun. Step size from the spectral norm of D.
m = projfun(m0);
Lc = norm(D, 2)^2;
step = 1 / max(Lc, eps);
for it = 1:iters
    g = D' * (D * m - T);
    m = projfun(m - step * g);
end
end


function v = ternary(c, a, b)
if c, v = a; else, v = b; end
end
