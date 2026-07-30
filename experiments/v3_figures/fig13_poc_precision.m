function fig13_poc_precision()
% FIG13  PoC robustness: plane bit depth, write error, and the phase-only case.
%
% Source: X5_assoc_recall/data.csv, optical arm at M = 64 (4x4 superpixel
%   grouping), r = 16.
%
% NO ERROR BARS HERE, AND THAT IS A PROPERTY OF THE DATA. X5 ran a single seed
% per configuration; the bit-depth and write-error sweeps were never repeated
% in round 2 (R4 re-ran the M sweep with 5 seeds but not the precision sweep).
% Drawing a CI would be inventing one. The single-seed status is stated on the
% figure itself so a reader cannot mistake these for repeated measurements.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'X5_assoc_recall', 'data.csv'));

opt64 = strcmp(d.model, 'optical') & d.M == 64;
base  = opt64 & isnan(d.bits) & d.write_err == 0;
acc0  = d.accuracy(base);
pair0 = d.paired_joint_accuracy(base);

f = S.fig(S.W2, 2.9);
axs = S.axgrid(f, 1, 2, struct('l', 0.66, 'r', 0.12, 'b', 0.80, 't', 0.26, 'gx', 0.72));

% ── (a) bit depth ──────────────────────────────────────────────────────
ax = axs(1); hold(ax, 'on');
mb = opt64 & ~isnan(d.bits);
sb = sortrows(d(mb, :), 'bits');
plot(ax, sb.bits, sb.accuracy, '-o', 'Color', S.col.red, 'MarkerSize', 4, ...
     'MarkerFaceColor', S.col.red, 'LineWidth', 1.3, 'DisplayName', 'accuracy');
plot(ax, sb.bits, sb.paired_joint_accuracy, '--s', 'Color', S.col.green, ...
     'MarkerSize', 4, 'MarkerFaceColor', S.col.green, 'LineWidth', 1.1, ...
     'DisplayName', 'paired-joint accuracy');
plot(ax, [3.4 8.6], [acc0 acc0], '-', 'Color', S.col.grey, 'LineWidth', 0.8, ...
     'DisplayName', 'unquantised');
plot(ax, [3.4 8.6], [0.125 0.125], ':', 'Color', S.col.black, ...
     'LineWidth', 0.8, 'DisplayName', 'chance');
% Phase-only belongs HERE, not on the write-error axis: it is a plane-precision
% constraint like bit depth, and plotting it against a write-error abscissa
% implied a 5.6% write error that was never run.
mp = strcmp(d.model, 'optical_phase_only');
if any(mp)
    plot(ax, [3.4 8.6], d.accuracy(mp) * [1 1], '-.', 'Color', S.col.blue, ...
         'LineWidth', 1.0, 'DisplayName', 'phase-only plane ($|m|=1$)');
end
set(ax, 'XLim', [3.4 8.6], 'YLim', [0.05 1.06], 'XTick', [4 6 8]);
xlabel(ax, 'plane bit depth', 'Interpreter', 'latex');
ylabel(ax, 'held-out accuracy', 'Interpreter', 'latex');
S.ax(ax);
S.panel(ax, 'a');
lg = legend(ax, 'Location', 'southeast', 'Box', 'off', 'Interpreter', 'latex', 'FontSize', S.fsLeg - 1);
lg.ItemTokenSize = [12 8];

% ── (b) write error + phase-only ───────────────────────────────────────
ax = axs(2); hold(ax, 'on');
mw = opt64 & isnan(d.bits) & d.write_err > 0;
sw = sortrows(d(mw, :), 'write_err');
xw = [0; sw.write_err] * 100;
yw = [acc0; sw.accuracy];
yp = [pair0; sw.paired_joint_accuracy];
plot(ax, xw, yw, '-o', 'Color', S.col.red, 'MarkerSize', 4, ...
     'MarkerFaceColor', S.col.red, 'LineWidth', 1.3, 'DisplayName', 'accuracy');
plot(ax, xw, yp, '--s', 'Color', S.col.green, 'MarkerSize', 4, ...
     'MarkerFaceColor', S.col.green, 'LineWidth', 1.1, ...
     'DisplayName', 'paired-joint accuracy');

plot(ax, [-0.3 5.4], [0.125 0.125], ':', 'Color', S.col.black, ...
     'LineWidth', 0.8, 'HandleVisibility', 'off');
set(ax, 'XLim', [-0.3 5.4], 'YLim', [0.05 1.06], 'XTick', [0 1 5]);
xlabel(ax, 'write error [\%]', 'Interpreter', 'latex');
S.ax(ax);
S.panel(ax, 'b');

annotation(f, 'textbox', [0.02 0.015 0.96 0.06], 'String', ...
   ['optical arm, $r=16$, $M=64$ ($4\times4$ superpixels). ' ...
    'Single seed per point -- the precision sweep was not repeated, ' ...
    'so no confidence intervals are shown.'], ...
   'Interpreter', 'latex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'VerticalAlignment', 'bottom');

S.export(f, 'fig13_poc_precision');
close(f);
end
