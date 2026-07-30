function [V, lam] = v3_mode_basis(z_mm, r, GRID)
% V3_MODE_BASIS  Top-r orthonormal modes of the propagate-and-truncate
% operator at distance z_mm -- the same construction as X1, exposed so X2 and
% X3 use a basis DERIVED FROM X1 rather than an invented one.
%
%   [V, lam] = v3_mode_basis(z_mm, r)
%
%   V   : (1024 x r) complex, orthonormal columns (aperture-plane modes,
%         each reshapeable to 32x32)
%   lam : (r x 1) power throughput of each mode at that distance
%
% Cached under v3_results/_cache/.

cfg = v3_config();
if nargin < 3 || isempty(GRID), GRID = 256; end
N = cfg.N_ap;  M = N * N;

cache_dir = fullfile(cfg.results_root, '_cache');
if ~exist(cache_dir, 'dir'), mkdir(cache_dir); end
cache_f = fullfile(cache_dir, sprintf('modebasis_z%.4f_g%d.mat', z_mm, GRID));

if exist(cache_f, 'file')
    S = load(cache_f);
else
    addpath(cfg.room_editor);
    r0 = floor((GRID - N) / 2) + 1;  r1 = r0 + N - 1;
    T = complex(zeros(M, M));
    buf = complex(zeros(GRID, GRID));
    for p = 1:M
        [pr, pc] = ind2sub([N N], p);
        buf(:) = 0;
        buf(r0 + pr - 1, r0 + pc - 1) = 1;
        out = asm_propagate(buf, z_mm, cfg.dx_mm, cfg.lambda_mm);
        crop = out(r0:r1, r0:r1);
        T(:, p) = crop(:);
    end
    G = T' * T;  G = (G + G') / 2;
    [Vf, D] = eig(G, 'vector');
    [lamf, ord] = sort(real(D), 'descend');
    Vf = Vf(:, ord);
    S = struct('V', Vf, 'lam', max(lamf, 0));
    save(cache_f, '-struct', 'S', '-v7.3');
end

V   = S.V(:, 1:r);
lam = S.lam(1:r);
end
