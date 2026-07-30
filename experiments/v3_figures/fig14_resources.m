function fig14_resources()
% FIG14  Resource comparison across the five configurations.
%
%   (a) context-state numbers per block, by variant and r, log y.
%   (b) WHERE THE OPTICAL PATH LOSES. The factored optical variant needs the
%       same coefficient count as the factored digital one, but only the
%       well-conditioned part of its dictionary is actually usable, so the
%       capacity it can supply falls far short of what the model requires.
%       A figure that showed only panel (a) would report a tie and would not
%       be believed.
%
% Source: X6_resources/data_comparison.csv
%   columns context_numbers, usable_after_X3a_conditioning, ratio_to_full_linear

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'X6_resources', 'data_comparison.csv'));

vars = unique(d.variant, 'stable');
vdsp = {'1 exact KV', '2 full linear', '3 fact. digital', ...
        '4 fact. OPTICAL', '5 digital r,M'};
rs = [16 32 64];

f = S.fig(S.W2, 3.2);
axs = S.axgrid(f, 1, 2, struct('l', 0.70, 'r', 0.12, 'b', 1.26, 't', 0.26, 'gx', 0.78));

% ── (a) context numbers ────────────────────────────────────────────────
ax = axs(1); hold(ax, 'on');
Y = zeros(numel(vars), 3);
for i = 1:numel(vars)
    for j = 1:3
        Y(i, j) = d.context_numbers(strcmp(d.variant, vars{i}) & d.r == rs(j));
    end
end
hb = bar(ax, 1:numel(vars), Y, 0.80, 'EdgeColor', 'none');
hb(1).FaceColor = S.col.red; hb(2).FaceColor = S.col.ochre; hb(3).FaceColor = S.col.blue;
set(ax, 'YScale', 'log', 'YLim', [30 6e5], 'XLim', [0.4 numel(vars) + 0.6]);
set(ax, 'XTick', 1:numel(vars), 'XTickLabel', vdsp, 'XTickLabelRotation', 30);
ylabel(ax, 'context-state numbers / block', 'Interpreter', 'latex');
S.ax(ax);
lg = legend(ax, hb, {'$r=16$', '$r=32$', '$r=64$'}, 'Interpreter', 'latex', ...
            'Orientation', 'horizontal', 'Box', 'off', 'FontSize', S.fsLeg - 1);
lg.ItemTokenSize = [10 8];
set(lg, 'Units', 'normalized', 'Position', [0.06 0.185 0.40 0.05]);
S.panel(ax, 'a');

% ── (b) required vs actually usable, optical ───────────────────────────
ax = axs(2); hold(ax, 'on');
req = zeros(1, 3); usable = req;
for j = 1:3
    m = strcmp(d.variant, '4_factored_optical') & d.r == rs(j);
    req(j)    = d.context_numbers(m);
    usable(j) = d.usable_after_X3a_conditioning(m);
end
hb2 = bar(ax, 1:3, [req(:) usable(:)], 0.72, 'EdgeColor', 'none');
hb2(1).FaceColor = S.col.blue;  hb2(2).FaceColor = S.col.red;
for j = 1:3
    text(ax, j, max(req(j), usable(j)) * 1.35, ...
         sprintf('%.1f$\\times$ short', req(j) / max(usable(j), eps)), ...
         'Interpreter', 'latex', 'FontName', S.font, 'FontSize', S.fsAnn, ...
         'Color', S.col.black, 'HorizontalAlignment', 'center');
end
set(ax, 'YScale', 'log', 'YLim', [20 6e3], 'XLim', [0.4 3.6]);
set(ax, 'XTick', 1:3, 'XTickLabel', {'$r=16$', '$r=32$', '$r=64$'}, ...
        'TickLabelInterpreter', 'latex');
ylabel(ax, 'coefficients', 'Interpreter', 'latex');
title(ax, 'factored optical: required vs usable', 'Interpreter', 'none');
S.ax(ax);
lg2 = legend(ax, hb2, {'required ($M_{90}$ of X4)', ...
                       'usable (well-conditioned, X3a)'}, ...
             'Interpreter', 'latex', 'Orientation', 'vertical', 'Box', 'off', ...
             'FontSize', S.fsLeg - 1);
lg2.ItemTokenSize = [10 8];
set(lg2, 'Units', 'normalized', 'Position', [0.56 0.150 0.42 0.09]);
S.panel(ax, 'b');

annotation(f, 'textbox', [0.02 0.012 0.96 0.09], 'String', ...
   {['Variants 3, 4 and 5 store the SAME number of coefficients, so panel (a) ' ...
     'alone reports a tie between the digital and optical'], ...
    ['factored paths. Panel (b) is where the optical path loses: only the ' ...
     'well-conditioned part of its dictionary is usable.'], ...
    ['Not shown, and also against the optical path: 2 O/E/O conversions per ' ...
     'token per block, 28 for a 14-block model.']}, ...
   'Interpreter', 'tex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'VerticalAlignment', 'bottom');

S.export(f, 'fig14_resources');
close(f);
end
