function fig07_reachable_set()
% FIG07  Dictionary conditioning by mask family.
%   (a) effective rank with 95% CI, log y, with the r^2 ceilings drawn -- the
%       ceiling is why R1's ">=2x over random" clause was unreachable at r=16.
%   (b) mutual coherence.
%   (c) captured fraction of the X4 context subspace vs threshold tau.
%
% Source: R1_dictionary_design/data.csv (per-seed; flat and trained-AoA are
%   deterministic so they carry a single seed and legitimately have no CI).
%
% LAYOUT NOTE: the family legend lives in a strip BELOW the panels. Panel (c)
% has data in all four corners at r = 32, so any in-axes legend covered a
% curve; and the r^2 ceiling labels sit at the LEFT of panel (a), where the
% flat/trained bars are short, because at the right they collided with the
% optimised bars they are meant to be compared against.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
d = readtable(fullfile(res, 'R1_dictionary_design', 'data.csv'));

fams  = {'flat', 'trained_AoA', 'random', 'optimised'};
fdisp = {'flat', 'trained-AoA', 'random', 'optimised'};
fcol  = [S.col.lgrey; S.col.blue; S.col.ochre; S.col.red];
fls   = {':', '--', '-.', '-'};
fmk   = {'v', 's', '^', 'o'};
rs    = [16 32];

f = S.fig(S.W2, 3.3);
axs = S.axgrid(f, 1, 3, struct('l', 0.62, 'r', 0.10, 'b', 0.80, 't', 0.24, 'gx', 0.66));

    function [Y, LO, HI] = agg(col)
        Y = nan(4, 2); LO = Y; HI = Y;
        for i = 1:4
            for j = 1:2
                v = d.(col)(strcmp(d.family, fams{i}) & d.r == rs(j));
                Y(i, j) = mean(v);
                if numel(v) > 1
                    se = std(v) / sqrt(numel(v));
                    t  = tinv(0.975, numel(v) - 1);
                    LO(i, j) = Y(i, j) - t*se;  HI(i, j) = Y(i, j) + t*se;
                end
            end
        end
    end

    function hb = barci(ax, Y, LO, HI)
        hb = bar(ax, 1:4, Y, 0.78, 'EdgeColor', 'none');
        hb(1).FaceColor = S.col.red;  hb(2).FaceColor = S.col.blue;
        for j = 1:2
            xx = hb(j).XEndPoints; ok = isfinite(LO(:, j));
            errorbar(ax, xx(ok), Y(ok, j), Y(ok, j) - LO(ok, j), HI(ok, j) - Y(ok, j), ...
                     'LineStyle', 'none', 'Color', S.col.black, 'LineWidth', 0.7, ...
                     'CapSize', 2.5, 'HandleVisibility', 'off');
        end
    end

% ── (a) effective rank ─────────────────────────────────────────────────
ax = axs(1); hold(ax, 'on');
[Y, LO, HI] = agg('effective_rank');
hb = barci(ax, Y, LO, HI);
set(ax, 'YScale', 'log', 'YLim', [15 3000], 'XLim', [0.4 4.6]);
set(ax, 'XTick', 1:4, 'XTickLabel', fdisp, 'XTickLabelRotation', 22);
ylabel(ax, 'dictionary effective rank', 'Interpreter', 'latex');
S.ax(ax);
plot(ax, [0.4 4.6], [256 256],   '--', 'Color', S.col.red,  'LineWidth', 0.7, 'HandleVisibility','off');
plot(ax, [0.4 4.6], [1024 1024], '--', 'Color', S.col.blue, 'LineWidth', 0.7, 'HandleVisibility','off');
text(ax, 0.5, 300,  '$r^2=256$',  'Interpreter','latex','FontSize',S.fsAnn, ...
     'Color', S.col.red,  'HorizontalAlignment','left','VerticalAlignment','bottom');
text(ax, 0.5, 1200, '$r^2=1024$', 'Interpreter','latex','FontSize',S.fsAnn, ...
     'Color', S.col.blue, 'HorizontalAlignment','left','VerticalAlignment','bottom');
lg = legend(ax, hb, {'$r=16$', '$r=32$'}, 'Interpreter', 'latex', ...
            'Location', 'northeast', 'Box', 'off', 'FontSize', S.fsLeg - 1);
lg.ItemTokenSize = [10 8];
S.panel(ax, 'a');

% ── (b) coherence ──────────────────────────────────────────────────────
ax = axs(2); hold(ax, 'on');
[Y, LO, HI] = agg('coherence');
barci(ax, Y, LO, HI);
set(ax, 'YLim', [0 1.12], 'XLim', [0.4 4.6]);
set(ax, 'XTick', 1:4, 'XTickLabel', fdisp, 'XTickLabelRotation', 22);
ylabel(ax, 'mutual coherence $\max_{p\neq q}|\langle S_p,S_q\rangle|$', ...
       'Interpreter', 'latex');
S.ax(ax);
S.panel(ax, 'b');

% ── (c) captured fraction vs tau ───────────────────────────────────────
ax = axs(3); hold(ax, 'on');
taus = [0.1 0.01 0.001];
vn = d.Properties.VariableNames;
cand = vn(contains(vn, 'captured_tau'));      % readtable mangles the dots
for i = 1:4
    y = zeros(1, 3);
    for k = 1:3
        y(k) = mean(d.(cand{k})(strcmp(d.family, fams{i}) & d.r == 32));
    end
    plot(ax, taus, y, 'Color', fcol(i, :), 'LineWidth', 1.2, ...
         'LineStyle', fls{i}, 'Marker', fmk{i}, 'MarkerSize', 3.4, ...
         'MarkerFaceColor', fcol(i, :), 'DisplayName', fdisp{i});
end
set(ax, 'XScale', 'log', 'XDir', 'reverse', 'XLim', [8e-4 0.13], 'YLim', [0 1.12]);
set(ax, 'XTick', [1e-3 1e-2 1e-1]);
xlabel(ax, 'singular-value threshold $\tau$', 'Interpreter', 'latex');
ylabel(ax, 'captured fraction of X4 subspace', 'Interpreter', 'latex');
title(ax, '$r=32$', 'Interpreter', 'latex');
S.ax(ax);
S.panel(ax, 'c');

% ── shared family legend, below the panels ─────────────────────────────
lgf = legend(axs(3), 'Orientation', 'horizontal', 'Box', 'off', ...
             'FontSize', S.fsLeg - 0.5);
lgf.ItemTokenSize = [14 8];
set(lgf, 'Units', 'normalized', 'Position', [0.02 0.085 0.96 0.05]);
annotation(f, 'textbox', [0.02 0.025 0.96 0.045], 'String', ...
   'mask family (bars in a, b are grouped by r; lines in c are r = 32)', ...
   'Interpreter', 'tex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'VerticalAlignment', 'middle');

S.export(f, 'fig07_reachable_set');
close(f);
end
