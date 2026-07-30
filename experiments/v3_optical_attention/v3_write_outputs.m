function out_dir = v3_write_outputs(exp_dir_name, summary, csv_rows, raw)
% V3_WRITE_OUTPUTS  Emit the four mandated artefacts for one experiment.
%
%   out_dir = v3_write_outputs(exp_dir_name, summary, csv_rows, raw)
%
%   exp_dir_name : e.g. 'X1_mode_basis'  -> v3_results/X1_mode_basis/
%   summary      : struct matching the summary.json schema (provenance is
%                  merged in here so no caller has to remember it)
%   csv_rows     : MATLAB table, tidy long format, one row per measurement
%   raw          : struct saved verbatim to raw.mat
%
% Contract (from the prompt): data.csv and summary.json are read by a
% collaborator who cannot open .mat files. Nothing may live only in raw.mat.

cfg     = v3_config();
out_dir = fullfile(cfg.results_root, exp_dir_name);
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% ── provenance merge ────────────────────────────────────────────────────
prov = v3_provenance();
f = fieldnames(prov);
for i = 1:numel(f)
    summary.(f{i}) = prov.(f{i});
end

% ── summary.json ────────────────────────────────────────────────────────
txt = jsonencode(summary, 'PrettyPrint', true);
fid = fopen(fullfile(out_dir, 'summary.json'), 'w');
fwrite(fid, txt, 'char');
fclose(fid);

% ── data.csv ────────────────────────────────────────────────────────────
if ~isempty(csv_rows)
    writetable(csv_rows, fullfile(out_dir, 'data.csv'));
end

% ── raw.mat ─────────────────────────────────────────────────────────────
if ~isempty(raw)
    save(fullfile(out_dir, 'raw.mat'), '-struct', 'raw', '-v7.3');
end

fprintf('[v3] wrote %s\n', out_dir);
end
