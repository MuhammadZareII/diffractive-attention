function cfg = v3_config()
% V3_CONFIG  Single source of truth for the v3 numerical programme.
%
% Every constant here is taken from docs/STANDARDS.md. Nothing physical is
% invented locally: if a value is not in STANDARDS.md it is derived from one
% that is, and the derivation is stated in the comment.

here = fileparts(mfilename('fullpath'));

cfg = struct();

% ── STANDARDS.md §1 Operating frequency ─────────────────────────────────
cfg.fc_GHz     = 28.0;
cfg.lambda_mm  = 3e8 / 28e9 * 1e3;      % 10.7143 mm
cfg.dx_mm      = cfg.lambda_mm / 2;     % 5.3571 mm  (lambda/2 element pitch)

% ── STANDARDS.md §2 Physical aperture ───────────────────────────────────
cfg.N_ap       = 32;                            % elements per side
cfg.aperture_mm = cfg.N_ap * cfg.dx_mm;         % 171.43 mm
cfg.M_cell     = cfg.N_ap^2;                    % 1024 programmable cells (max)

% ── STANDARDS.md §4 Default architecture ────────────────────────────────
cfg.K_default  = 3;
cfg.L_mm       = 40.0;

% ── Paths ───────────────────────────────────────────────────────────────
cfg.repo_root   = fullfile(here, '..', '..');                 % Indoor Experiment/
cfg.room_editor = fullfile(cfg.repo_root, 'room_editor');
cfg.results_root = fullfile(cfg.repo_root, '..', 'D2NN LLM', 'paper', 'v3_results');
cfg.exp_root    = here;

% ── Reproducibility ─────────────────────────────────────────────────────
cfg.seed_default = 20260729;
end
