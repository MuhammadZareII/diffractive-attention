function run_all_figures()
% RUN_ALL_FIGURES  Regenerate every v3 preprint figure from the data in
% ../../../D2NN LLM/paper/v3_results/, into ../../../D2NN LLM/paper/figs_v3/.
%
%   >> run_all_figures
%
% No simulation is performed. Every figure script is also independently
% runnable, e.g.  >> fig11_writer
%
% Filenames are a contract: main_v3.tex \includegraphics these exact names.

here = fileparts(mfilename('fullpath'));
addpath(here);

figs = {@fig03_mode_spectra, ...
        @fig04_drift_components, ...
        @fig05_predistortion, ...
        @fig06_phase_masks, ...
        @fig07_reachable_set, ...
        @fig08_realisation_error, ...
        @fig09_compressibility, ...
        @fig10_compressibility_per_layer, ...
        @fig11_writer, ...
        @fig12_poc_accuracy, ...
        @fig13_poc_precision, ...
        @fig14_resources};

t0 = tic;
fprintf('\n=== v3 figures ===\n');
for i = 1:numel(figs)
    nm = func2str(figs{i});
    t = tic;
    try
        figs{i}();
    catch ME
        fprintf(2, 'FAILED %s: %s\n', nm, ME.message);
        rethrow(ME);
    end
    fprintf('  %-34s %5.1f s\n', nm, toc(t));
end
fprintf('=== %d figures in %.1f s ===\n\n', numel(figs), toc(t0));

d = fullfile(here, '..', '..', '..', 'D2NN LLM', 'paper', 'figs_v3');
p = dir(fullfile(d, 'fig*.pdf'));
fprintf('%d PDFs in %s\n', numel(p), d);
end
