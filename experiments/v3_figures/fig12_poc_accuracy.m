function fig12_poc_accuracy()
% FIG12  Associative-recall accuracy vs M, with 95% CIs (5 seeds).
%
% BROKEN Y AXIS, and why. Every model sits either at chance (~0.13) or at
% 0.85-1.00; the whole band between 0.15 and 0.80 is empty. A single linear
% axis spent two thirds of its height on nothing, so the plot is split: an
% upper axes for the working range and a lower axes for the chance level,
% with an explicit break mark. Both axes share the same x scale.
%
%   The eye is led to M = 64: 4x compression at r = 16, accuracy 0.9985.
%   M = 256 IS r^2 -- no compression at all -- and is marked as such.
%   The audited `full` baseline is drawn as a band because its CI OVERLAPS the
%   optical model's: round 1's "factored beats full" did not survive R4's
%   audit and this figure must not re-assert it.
%
% Source: R4_x5_audit/data_aggregate.csv

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
a = readtable(fullfile(res, 'R4_x5_audit', 'data_aggregate.csv'));

xb = [12 1400];
W = S.W1 * 1.62;  H = 3.0;
f = S.fig(W, H);
mL = 0.66; mR = 0.14; mB = 0.86; mT = 0.20; gapy = 0.10;
hTop = 1.36; hBot = H - mB - mT - gapy - hTop;
axT = axes(f, 'Units','normalized', ...
           'Position', [mL/W, (mB + hBot + gapy)/H, (W-mL-mR)/W, hTop/H]);
axB = axes(f, 'Units','normalized', ...
           'Position', [mL/W, mB/H, (W-mL-mR)/W, hBot/H]);

mods = {'optical', 'digital'};
mcol = [S.col.red; S.col.blue];
mls  = {'-', '--'};
mmk  = {'o', 's'};

for k = 1:2
    ax = [axT axB]; ax = ax(k); hold(ax, 'on');

    % audited `full` baseline band
    mf = strcmp(a.model, 'full') & a.lr == 0.003;
    fm = a.accuracy_mean(mf); flo = a.accuracy_ci_lo(mf); fhi = a.accuracy_ci_hi(mf);
    fill(ax, [xb fliplr(xb)], [flo flo fhi fhi], S.col.grey, 'FaceAlpha', 0.18, ...
         'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(ax, xb, [fm fm], '-', 'Color', S.col.grey, 'LineWidth', 1.0, ...
         'DisplayName', sprintf('full, audited = %.3f', fm));

    mn = strcmp(a.model, 'none');
    plot(ax, xb, [0.125 0.125], ':', 'Color', S.col.black, 'LineWidth', 0.9, ...
         'DisplayName', 'chance = 0.125');
    plot(ax, xb, a.accuracy_mean(mn) * [1 1], '-.', 'Color', S.col.lgrey, ...
         'LineWidth', 1.0, 'DisplayName', sprintf('no context = %.3f', a.accuracy_mean(mn)));

    for i = 1:2
        m = strcmp(a.model, mods{i}) & strcmp(a.phase, 'sweep');
        s = sortrows(a(m, :), 'M');
        errorbar(ax, s.M, s.accuracy_mean, ...
                 s.accuracy_mean - s.accuracy_ci_lo, s.accuracy_ci_hi - s.accuracy_mean, ...
                 'Color', mcol(i, :), 'LineStyle', mls{i}, 'Marker', mmk{i}, ...
                 'MarkerSize', 4, 'MarkerFaceColor', mcol(i, :), 'LineWidth', 1.3, ...
                 'CapSize', 3, 'DisplayName', [mods{i} ' (factored)']);
    end

    mo = strcmp(a.model, 'optical_optimised_stack');
    if any(mo)
        % nudged right and open-faced: it lands within 0.005 of the
        % baseline-stack optical point and would otherwise hide it
        errorbar(ax, a.M(mo) * 1.22, a.accuracy_mean(mo), ...
                 a.accuracy_mean(mo) - a.accuracy_ci_lo(mo), ...
                 a.accuracy_ci_hi(mo) - a.accuracy_mean(mo), ...
                 'Color', S.col.green, 'LineStyle', 'none', 'Marker', 'd', ...
                 'MarkerSize', 5.5, 'MarkerFaceColor', 'w', 'LineWidth', 1.2, ...
                 'CapSize', 3, 'DisplayName', 'optical, R1-optimised stack');
    end

    set(ax, 'XScale', 'log', 'XLim', xb);
    set(ax, 'XTick', [16 64 256 1024], 'XTickLabel', {'16','64','256','1024'});
    plot(ax, [256 256], [0 1.2], '-', 'Color', S.col.lgrey, 'LineWidth', 0.7, ...
         'HandleVisibility', 'off');
end

% upper: working range; lower: chance range
% lower bound 0.72, not 0.80: the R1-optimised stack CI reaches 0.752 and was
% being clipped at the break on the previous pass
set(axT, 'YLim', [0.72 1.03], 'YTick', 0.75:0.05:1.0);
set(axB, 'YLim', [0.10 0.16], 'YTick', [0.10 0.14]);
set(axT, 'XTickLabel', []);
S.ax(axT); S.ax(axB);
xlabel(axB, 'M (addressable plane coefficients)', 'Interpreter', 'latex');
ylabel(axT, 'held-out accuracy', 'Interpreter', 'latex');
set(get(axT,'YLabel'), 'Units','normalized', 'Position', [-0.085 0.12 0]);

% break marks on the facing edges
brk(f, axT, 'bottom', S);
brk(f, axB, 'top', S);

% M = r^2 marker and the M = 64 call-out, both in the upper axes
text(axT, 268, 0.790, {'$M=r^2$:', 'no compression'}, 'Interpreter', 'latex', ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'VerticalAlignment', 'middle');
plot(axT, [64 64], [0.900 0.985], '-', 'Color', S.col.red, 'LineWidth', 0.7, ...
     'HandleVisibility', 'off');
text(axT, 64, 0.890, {'$M=64$: $4\times$ compression', '$0.9985$'}, ...
     'Interpreter', 'latex', 'FontSize', S.fsAnn, 'Color', S.col.red, ...
     'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');

lg = legend(axT, 'Orientation', 'horizontal', 'NumColumns', 3, 'Box', 'off', ...
            'FontSize', S.fsLeg - 1);
lg.ItemTokenSize = [12 8];
set(lg, 'Units', 'normalized', 'Position', [0.02 0.015 0.96 0.16]);

S.export(f, 'fig12_poc_accuracy');
close(f);
end


function brk(f, ax, side, S)
% Two short diagonal strokes across the axis line, marking the scale break.
p = get(ax, 'Position');
if strcmp(side, 'bottom'), y = p(2); else, y = p(2) + p(4); end
dx = 0.010; dy = 0.012;
for x0 = [p(1), p(1) + p(3)]
    annotation(f, 'line', [x0-dx x0+dx], [y-dy y+dy], ...
               'Color', S.col.black, 'LineWidth', 0.7);
end
end
