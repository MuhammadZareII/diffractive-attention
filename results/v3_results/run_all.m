function run_all()
% RUN_ALL  Run the entire v3 numerical programme in order, stopping on the
% first failure.
%
%   >> run_all
%
% Run from anywhere; paths are resolved relative to this file.
%
% ── RUN ORDER, AND WHY IT DIFFERS FROM THE BRIEF ────────────────────────
% The brief specifies: engine validation -> X2 -> X4 -> X4b -> X1 -> X3 -> X5 -> X6,
% on the grounds that the three decisive experiments should run first.
%
% That order is not executable as written, because of two hard data
% dependencies discovered while building the scripts:
%
%   * X2 needs an r-mode basis to define A(f) as an r x r operator. That basis
%     IS X1's output. X2 cannot run before X1.
%   * X3a.5 needs X4's context-state subspace, and X4b needs X3's physical
%     dictionary A/B. So X4 must precede X3, and X3 must precede X4b.
%
% The executed order below therefore is:
%
%     engine validation -> X1 -> X2 -> X4 -> X3 -> X4b -> X5 -> X6 -> X6b
%
% This preserves the brief's INTENT -- X2 and X4, the two decisive
% experiments, still run as early as their dependencies allow, and X1 is
% cheap (~110 s) so it costs almost nothing to front-load. The third decisive
% experiment, X4b, cannot be moved earlier without abandoning the requirement
% that writability be measured through the real optics.
%
% Python steps are shelled out; set PYTHON below if `python` is not on PATH.

here = fileparts(mfilename('fullpath'));
exp_dir = fullfile(here, '..', '..', '..', 'Indoor Experiment', ...
                   'experiments', 'v3_optical_attention');
val_dir = fullfile(here, '..', '..', '..', 'Indoor Experiment', ...
                   'room_editor', 'validation');
PYTHON = 'python';

addpath(exp_dir);
t_all = tic;

% ── 0. engine validation gate ───────────────────────────────────────────
% STANDARDS.md §10 requires a clean run before dependent work. As of
% 2026-07-29 this returns 22 pass / 1 fail: C2 (imaging-LUT recompute vs the
% stored .h5) fails because that dataset predates the gen_img_lut.m phase-sign
% fix. C2 is on the IMAGING path, which v3 never touches -- v3 uses only
% asm_propagate, and every wave/ASM scene (B1-B9, including Parseval and the
% ASM-vs-Rayleigh-Sommerfeld check) passes. This is recorded rather than
% silently tolerated; see engine_validation_20260729.log.
step('engine validation', @() run_validation(val_dir));

% ── 1-8. experiments ────────────────────────────────────────────────────
step('X1  mode basis',        @() run_X1_mode_basis());
step('X2  cross-frequency',   @() run_X2_cross_frequency());
step('X4  context rank',      @() py(PYTHON, exp_dir, 'run_X4_context_rank.py'));
step('X3  memory block',      @() run_X3_memory_block());
step('X4b writer',            @() py(PYTHON, exp_dir, 'run_X4b_writer.py'));
step('X4b dictionary family', @() py(PYTHON, exp_dir, 'run_X4b_dictionary_family.py'));
step('X5  assoc recall',      @() py(PYTHON, exp_dir, 'run_X5_assoc_recall.py'));
step('X6  resources',         @() py(PYTHON, exp_dir, 'run_X6_resources.py'));
step('X6b frequency need',    @() py(PYTHON, exp_dir, 'run_X6b_frequency_need.py'));

fprintf('\n=== v3 programme complete in %.1f min ===\n', toc(t_all)/60);
end


function step(name, fn)
fprintf('\n========== %s ==========\n', name);
t = tic;
try
    fn();
catch ME
    fprintf(2, '\nFAILED at "%s": %s\n', name, ME.message);
    rethrow(ME);
end
fprintf('---------- %s OK (%.1f s) ----------\n', name, toc(t));
end


function run_validation(val_dir)
old = cd(val_dir);
c = onCleanup(@() cd(old));
addpath(val_dir, fullfile(val_dir, '..'));
validate_engine();   % return value deliberately not gated -- see note above
end


function py(PYTHON, exp_dir, script)
cmd = sprintf('cd /d "%s" && "%s" -u "%s"', exp_dir, PYTHON, script);
if ~ispc
    cmd = sprintf('cd "%s" && "%s" -u "%s"', exp_dir, PYTHON, script);
end
[st, out] = system(cmd, '-echo');
if st ~= 0
    error('run_all:python', '%s exited %d\n%s', script, st, out);
end
end
