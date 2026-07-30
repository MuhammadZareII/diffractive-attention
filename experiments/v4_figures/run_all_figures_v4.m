function run_all_figures_v4()
% RUN_ALL_FIGURES_V4  Regenerate every v4 figure from v3_results/.
%
%   NO SIMULATION IS RUN. Every number is read from
%   ../../../D2NN LLM/paper/v3_results/ and written to
%   ../../../D2NN LLM/paper/figs_v4/.
%
%   Figures inherited unchanged from figs_v3 are NOT regenerated here:
%   main_v4.tex carries both directories on its \graphicspath, with figs_v4
%   first, so an inherited figure resolves to the v3 file untouched.

here = fileparts(mfilename('fullpath'));
addpath(here);

figs = {'fig15_tolerance_sweep', 'fig16_error_model', ...
        'fig17_throughput_conditioning', 'fig18_K_sweep', ...
        'fig07_reachable_set', 'fig08_realisation_error'};

t0 = tic;
for i = 1:numel(figs)
    ti = tic;
    feval(figs{i});
    fprintf('  [%d/%d] %-32s %5.1f s\n', i, numel(figs), figs{i}, toc(ti));
    close all;
end
fprintf('[figs_v4] %d figures in %.1f s\n', numel(figs), toc(t0));
end
