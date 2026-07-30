function fig08_realisation_error()
% FIG08  Realisation error against plane bit depth: machine precision against
%        a regularised writer, at r = 32.
%
%   MODIFIED FOR v4. The v3 version plotted only the machine-precision writer,
%   which at r = 32 leaves the readable range entirely (84.0 and 9.10 at 8 bits)
%   and made the architecture look unusable there. Both writers are now on one
%   axis: the SAME dictionary and the SAME quantiser, differing only in the
%   tolerance at which D^+ is formed.
%
%   SOURCE CORRECTION. The v3 figure took its curves from
%   R1_dictionary_design/data_X3b.csv. Those values are NOT machine precision --
%   HANDOFF item 4 records that X3b was re-measured with a rank-truncated
%   pseudo-inverse after the original D\T solve was withdrawn, so X3b's 8-bit
%   r = 32 entry is 1.19, already regularised. Using it as the unregularised arm
%   would understate the effect by a factor of ~70. Both arms are therefore
%   taken from R7, which records the full tolerance sweep.
%
%   r = 16 IS NOT DRAWN. Every family clears the 0.5 criterion there by two
%   orders of magnitude and the panel carries no information; fig15(a) already
%   shows that rank across the whole tolerance axis.
%
% Source: R7_regularised_writer/data.csv, synthetic arm, T = 64, hard
%   truncation, geometric mean over 5 seeds. Machine precision is tau = 2e-13;
%   the regularised arm is the minimum over the tolerance grid.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results', 'R7_regularised_writer');
d  = readtable(fullfile(res, 'data.csv'));
hd = readtable(fullfile(res, 'data_headline.csv'));
d = d(strcmp(d.source, 'synthetic') & d.context_length == 64 & ...
      strcmp(d.reg, 'truncate') & d.r == 32, :);

fams  = {'trained_AoA', 'random', 'optimised'};
fdisp = {'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.blue; S.col.ochre; S.col.red];
fmk   = {'s', '^', 'o'};
bb    = [6 8];
cols  = {'q6_iq', 'q8_iq'};

f = S.fig(S.W1, 3.2);
axs = S.axgrid(f, 1, 1, struct('l', 0.66, 'r', 0.14, 'b', 0.52, 't', 0.26));
ax = axs(1); hold(ax, 'on');

for i = 1:3
    g = d(strcmp(d.family, fams{i}), :);
    ymp = nan(1, 2); yrg = nan(1, 2);
    for k = 1:2
        mp = g.param < 1e-12;                       % machine precision
        ymp(k) = gmean(g.(cols{k})(mp));
        [~, ~, gi] = unique(g.param);               % min over tolerance
        yrg(k) = min(accumarray(gi, g.(cols{k}), [], @gmean));
    end
    % The 8-bit machine-precision point is taken from data_headline.csv, the
    % canonical column the paper quotes (84.0 / 9.10). Recomputing it here as a
    % geometric mean over seeds gives 83.9 / 8.95 -- close, but it would print
    % a different number in the figure than in the text.
    hq = hd.q8_at_machine_prec(strcmp(hd.source, 'synthetic') & hd.r == 32 & ...
                               strcmp(hd.family, fams{i}));
    if ~isempty(hq), ymp(2) = hq(1); end
    plot(ax, bb, ymp, 'Color', fcol(i, :), 'LineStyle', ':', 'Marker', fmk{i}, ...
         'MarkerSize', 3.8, 'MarkerFaceColor', 'w', 'LineWidth', 1.0, ...
         'HandleVisibility', 'off');
    plot(ax, bb, yrg, 'Color', fcol(i, :), 'LineStyle', '-', 'Marker', fmk{i}, ...
         'MarkerSize', 3.8, 'MarkerFaceColor', fcol(i, :), 'LineWidth', 1.4, ...
         'DisplayName', fdisp{i});
    text(ax, 8.12, ymp(2), sprintf('%.3g', ymp(2)), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'Color', fcol(i, :), ...
         'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
    text(ax, 8.12, yrg(2), sprintf('%.3f', yrg(2)), 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'Color', fcol(i, :), ...
         'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
end

set(ax, 'YScale', 'log', 'XLim', [5.5 9.3], 'XTick', bb, ...
        'YLim', [5e-2 4e2]);
S.href(ax, 0.5, '0.5 criterion', 'right');
xlabel(ax, 'plane bit depth', 'Interpreter', 'latex');
ylabel(ax, 'relative realisation error', 'Interpreter', 'latex');
title(ax, '$r = 32$', 'Interpreter', 'latex');
% The mid band is empty: the machine-precision curves sit above 8 and the
% regularised ones below 1, so nothing crosses y = 2-7.
text(ax, 5.62, 6.5, ['dotted + open: machine precision' newline ...
     'solid + filled: regularised'], 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'VerticalAlignment', 'top');
lg = legend(ax, 'Location', 'southwest'); set(lg, 'Box', 'off', ...
     'FontSize', S.fsLeg, 'FontName', S.font, 'ItemTokenSize', [11 6]);
S.ax(ax);

S.export(f, 'fig08_realisation_error');
end


function g = gmean(x)
x = x(x > 0 & isfinite(x));
if isempty(x), g = NaN; else, g = exp(mean(log(x))); end
end
