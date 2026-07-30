function v3_savefig(fh, out_dir, name)
% V3_SAVEFIG  Write fig_<name>.pdf and fig_<name>.png (200 dpi) side by side.
set(fh, 'Color', 'w');
base = fullfile(out_dir, ['fig_' name]);
exportgraphics(fh, [base '.pdf'], 'ContentType', 'vector');
exportgraphics(fh, [base '.png'], 'Resolution', 200);
close(fh);
end
