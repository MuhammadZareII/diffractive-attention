function fig11_writer()
% FIG11  The paper's key comparison: learned writers vs the CLOSED-FORM writer.
%
%   (a) held-out reconstruction error on a log axis spanning 1e-15 to 1. The
%       learned arms (R2: A frozen-AoA, B frozen-optimised, C joint, C+gated)
%       all sit at 0.74-0.93; the closed-form writer sits at 1e-15 to 1e-12.
%       That 11-14 order-of-magnitude gap is the result.
%   (b) what actually binds instead: coefficient amplification ||m||/||S|| and
%       the 8-bit / 1%-write-error realisation errors it produces.
%
% Source: R2_writer_arms/data_aggregate.csv (learned, mean + 95% CI, 5 seeds)
%         R6_closed_form_writer/data.csv    (closed form, 60 prompts per cell)
%
% NOTE ON THE R2 BARS: R2's own summary reports these as evidence that the
% additive rule fails "structurally". R6 shows that conclusion was wrong -- an
% exactly additive writer exists in closed form, g(z) = D^+ vec(phi(k) v^T) --
% so panel (a) is drawn to make the learned/closed-form contrast, not the
% arm-to-arm contrast, the thing the eye lands on.

S = figstyle();
res = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', ...
               'D2NN LLM', 'paper', 'v3_results');
R2 = readtable(fullfile(res, 'R2_writer_arms', 'data_aggregate.csv'));
% pandas writes booleans as the strings True/False, so readtable gives text
R2.gated = strcmpi(string(R2.gated), "True");
R6 = readtable(fullfile(res, 'R6_closed_form_writer', 'data.csv'));

f = S.fig(S.W2, 3.2);
axs = S.axgrid(f, 1, 2, struct('l', 0.72, 'r', 0.60, 'b', 0.86, 't', 0.26, 'gx', 0.98));

% ── (a) learned vs closed form ─────────────────────────────────────────
ax = axs(1); hold(ax, 'on');
rs = [16 32];
armk = {'A', 'B', 'C'};
lab  = {'A: frozen AoA', 'B: frozen optim.', 'C: joint', 'C + gated', ...
        'closed form'};
X = 1:5;
for j = 1:2
    y = nan(1, 5); lo = y; hi = y;
    for a = 1:3
        m = R2.r == rs(j) & strcmp(R2.arm, armk{a}) & ~R2.gated;
        y(a)  = R2.heldout_rel_err_mean(m);
        lo(a) = R2.heldout_rel_err_ci_lo(m);
        hi(a) = R2.heldout_rel_err_ci_hi(m);
    end
    m = R2.r == rs(j) & strcmp(R2.arm, 'C') & R2.gated;
    if any(m)
        y(4) = R2.heldout_rel_err_mean(m);
        lo(4) = R2.heldout_rel_err_ci_lo(m); hi(4) = R2.heldout_rel_err_ci_hi(m);
    end
    v = R6.additive_rel_err(R6.r == rs(j));
    y(5) = mean(v); lo(5) = min(v); hi(5) = max(v);

    sp = struct('c', S.col.red, 'ls', 'none', 'mk', 'o');
    if j == 2, sp = struct('c', S.col.blue, 'ls', 'none', 'mk', 's'); end
    xx = X + (j - 1.5) * 0.16;
    errorbar(ax, xx, y, y - lo, hi - y, 'LineStyle', 'none', 'Color', sp.c, ...
             'Marker', sp.mk, 'MarkerSize', 4.4, 'MarkerFaceColor', sp.c, ...
             'LineWidth', 1.1, 'CapSize', 3, ...
             'DisplayName', sprintf('$r=%d$', rs(j)));
end
set(ax, 'YScale', 'log', 'YLim', [1e-16 3], 'XLim', [0.4 5.6]);
set(ax, 'XTick', X, 'XTickLabel', lab, 'XTickLabelRotation', 30);
set(ax, 'YTick', 10.^(-15:3:0));
ylabel(ax, 'held-out $\|S-\hat S\|_F/\|S\|_F$', 'Interpreter', 'latex');
S.ax(ax);
plot(ax, [0.4 5.6], [0.4 0.4], '-', 'Color', S.col.grey, 'LineWidth', 0.6, ...
     'HandleVisibility', 'off');
% label the threshold BELOW its line: the learned arms sit right on top of it
text(ax, 0.5, 0.28, ' R2 falsifier threshold 0.4', 'FontName', S.font, ...
     'FontSize', S.fsAnn, 'Color', S.col.grey, 'VerticalAlignment', 'top');
annotation(f, 'doublearrow', [0.335 0.335], [0.335 0.815], 'Color', S.col.black, ...
           'Head1Length', 3.5, 'Head2Length', 3.5, 'Head1Width', 3.5, 'Head2Width', 3.5);
% plain-text object: '--' would print as two hyphens, so use an en dash
text(ax, 4.62, 1e-7, {['11' char(8211) '14 orders'], 'of magnitude'}, ...
     'FontName', S.font, 'FontSize', S.fsAnn, 'Color', S.col.black, ...
     'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
lg = legend(ax, 'Location', 'southwest', 'Box', 'off', 'Interpreter', 'latex', ...
            'FontSize', S.fsLeg - 0.5);
lg.ItemTokenSize = [10 8];
S.panel(ax, 'a');

% ── (b) what actually binds: amplification and precision ───────────────
ax = axs(2); hold(ax, 'on');
cats = {'16-trained_AoA', '16-random', '32-trained_AoA', '32-random'};
cdsp = {'$r$16 tr.', '$r$16 rnd', '$r$32 tr.', '$r$32 rnd'};
q8 = zeros(1, 4); w1 = q8; amp = q8;
for i = 1:4
    p = split(cats{i}, '-');
    m = R6.r == str2double(p{1}) & strcmp(R6.family, p{2});
    q8(i)  = mean(R6.quant8_rel_err(m));
    w1(i)  = mean(R6.write_err1pct_rel_err(m));
    amp(i) = mean(R6.coef_amplification(m));
end
yyaxis(ax, 'left');
hb = bar(ax, 1:4, [q8(:) w1(:)], 0.74, 'EdgeColor', 'none');
hb(1).FaceColor = S.col.red;  hb(2).FaceColor = S.col.ochre;
set(ax, 'YScale', 'log', 'YLim', [3e-3 3e2], 'YColor', S.col.black);
ylabel(ax, 'realisation error', 'Interpreter', 'latex');
plot(ax, [0.4 4.6], [0.5 0.5], '-', 'Color', S.col.grey, 'LineWidth', 0.6);
text(ax, 0.5, 0.62, ' 0.5', 'FontName', S.font, 'FontSize', S.fsAnn, ...
     'Color', S.col.grey, 'VerticalAlignment', 'bottom');

yyaxis(ax, 'right');
plot(ax, 1:4, amp, '-o', 'Color', S.col.blue, 'MarkerSize', 4, ...
     'MarkerFaceColor', S.col.blue, 'LineWidth', 1.3);
set(ax, 'YScale', 'log', 'YLim', [50 1e6], 'YColor', S.col.blue);
ylabel(ax, '$\|m\|/\|S\|$', 'Interpreter', 'latex');

set(ax, 'XLim', [0.4 4.6], 'XTick', 1:4, 'XTickLabel', cdsp, ...
        'TickLabelInterpreter', 'latex');
S.ax(ax);
lg2 = legend(ax, hb, {'8-bit plane', '1\% write error'}, 'Box', 'off', ...
             'Location', 'northwest', 'Interpreter', 'latex', ...
             'FontSize', S.fsLeg - 1);
lg2.ItemTokenSize = [10 8];
S.panel(ax, 'b');

annotation(f, 'textbox', [0.02 0.012 0.96 0.06], 'String', ...
   {['(a) the closed-form writer is exactly additive by construction, so it ' ...
     'reconstructs to machine precision;'], ...
    ['(b) its coefficients are enormous, and THAT is what 8-bit hardware and ' ...
     '1\% write error destroy.']}, ...
   'Interpreter', 'latex', 'EdgeColor', 'none', 'FontName', S.font, ...
   'FontSize', S.fsAnn - 0.5, 'Color', S.col.grey, 'VerticalAlignment', 'bottom');

S.export(f, 'fig11_writer');
close(f);
end
