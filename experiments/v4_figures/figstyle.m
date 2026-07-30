function S = figstyle()
% FIGSTYLE  Single source of house style for every v3/v4 preprint figure.
%   Byte-identical to Indoor Experiment/experiments/v3_figures/figstyle.m
%   except for outdir(), which points at figs_v4. See the note there.
%
%   S = figstyle();
%   f  = S.fig(7.0, 3.2);          % double-column, 3.2 in tall
%   ax = S.ax(subplot(1,2,1));     % apply tick/font/box conventions
%   S.panel(ax, 'a');              % bold panel letter outside the axes
%   S.export(f, 'fig03_mode_spectra');
%
% RULES ENCODED HERE (from the figure brief):
%   * single column 3.4 in, double column 7.0 in, never taller than 4.2 in
%   * serif everywhere; 8 pt labels, 7 pt ticks, 8 pt legend, 9 pt panel letters
%   * font size on the PAGE must match body text -- so the figure is created at
%     final physical size and never scaled down on export
%   * colourblind-safe palette, and colour is never the only channel: every
%     helper that returns a colour also returns a line style and a marker
%   * ticks inward on all four sides, no grid unless values must be read off,
%     no legend box, no shadows
%   * export vector .pdf for LaTeX and 300 dpi .png alongside

% ── canvas ──────────────────────────────────────────────────────────────
S.W1 = 3.4;      % single-column width  [in]
S.W2 = 7.0;      % double-column width  [in]
S.HMAX = 4.2;    % hard height cap      [in]

% ── type ────────────────────────────────────────────────────────────────
S.font   = 'Times New Roman';
S.fsAxis = 8;    % axis labels
S.fsTick = 7;    % tick labels
S.fsLeg  = 8;    % legend
S.fsPan  = 9;    % panel letter
S.fsAnn  = 7;    % in-plot annotation

% ── palette (colourblind-safe, fixed meaning across the whole paper) ────
S.col.red    = [180  51  31]/255;   % primary / signal
S.col.green  = [ 46 125  82]/255;   % programmable / state
S.col.blue   = [ 47  93 138]/255;   % fixed optics
S.col.ochre  = [138 106  47]/255;   % fourth series
S.col.grey   = [110 110 110]/255;   % reference lines
S.col.lgrey  = [175 175 175]/255;   % bands / fills
S.col.black  = [ 20  20  20]/255;

% Ordered series list: colour + line style + marker together, so a reader in
% greyscale still separates the series.
S.series = { ...
    struct('c', S.col.red,   'ls', '-',  'mk', 'o'), ...
    struct('c', S.col.blue,  'ls', '--', 'mk', 's'), ...
    struct('c', S.col.green, 'ls', '-.', 'mk', '^'), ...
    struct('c', S.col.ochre, 'ls', ':',  'mk', 'd'), ...
    struct('c', S.col.grey,  'ls', '-',  'mk', 'v')};

% Fixed mask-family encoding, used identically in fig06/07/08/11.
S.fam.flat        = struct('c', S.col.lgrey, 'ls', ':',  'mk', 'v', 'name', 'flat');
S.fam.trained_AoA = struct('c', S.col.blue,  'ls', '--', 'mk', 's', 'name', 'trained-AoA');
S.fam.random      = struct('c', S.col.ochre, 'ls', '-.', 'mk', '^', 'name', 'random');
S.fam.optimised   = struct('c', S.col.red,   'ls', '-',  'mk', 'o', 'name', 'optimised');

S.fig    = @newfig;
S.axgrid = @axgrid;
S.ax     = @styleax;
S.panel  = @panelletter;
S.export = @exportfig;
S.eb     = @errbar;
S.href   = @hrefline;
S.outdir = @outdir;
end


% ═══════════════════════════════════════════════════════════════════════
function f = newfig(w_in, h_in)
% Create a figure at its FINAL physical size. Never scale on export.
S = figstyle();
h_in = min(h_in, S.HMAX);
f = figure('Units', 'inches', 'Position', [1 1 w_in h_in], ...
           'Color', 'w', 'PaperUnits', 'inches', ...
           'PaperSize', [w_in h_in], 'PaperPosition', [0 0 w_in h_in], ...
           'InvertHardcopy', 'off');
set(f, 'DefaultAxesFontName', S.font, 'DefaultTextFontName', S.font);
end


function axs = axgrid(f, nr, nc, m)
% Explicit axes grid with margins specified in INCHES.
%
% tiledlayout with 'compact' padding leaves no room above the axes, so a panel
% letter placed outside gets clipped at the figure edge -- caught on the first
% self-check pass of fig03. Positioning axes explicitly is the only reliable
% way to reserve that space at a fixed physical size, and it also keeps the
% plot box identical across figures, which tiledlayout does not guarantee when
% label lengths differ.
%
%   m.l  left margin   (room for y label + ticks)
%   m.r  right margin
%   m.b  bottom margin (room for x label + ticks)
%   m.t  top margin    (room for the panel letter)
%   m.gx horizontal gap between columns
%   m.gy vertical gap between rows
if nargin < 4, m = struct(); end
d = struct('l', 0.60, 'r', 0.12, 'b', 0.48, 't', 0.26, 'gx', 0.62, 'gy', 0.46);
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(m, fn{i}), m.(fn{i}) = d.(fn{i}); end
end

p = get(f, 'Position');  W = p(3);  H = p(4);
aw = (W - m.l - m.r - (nc - 1) * m.gx) / nc;      % axes width  [in]
ah = (H - m.b - m.t - (nr - 1) * m.gy) / nr;      % axes height [in]
if aw <= 0 || ah <= 0
    error('figstyle:axgrid', ...
          'margins exceed canvas: %.2f x %.2f in for %dx%d', W, H, nr, nc);
end

axs = gobjects(nr, nc);
for i = 1:nr
    for j = 1:nc
        x0 = m.l + (j - 1) * (aw + m.gx);
        y0 = m.b + (nr - i) * (ah + m.gy);
        axs(i, j) = axes(f, 'Units', 'normalized', ...
                         'Position', [x0/W, y0/H, aw/W, ah/H]);
    end
end
end


function ax = styleax(ax, showgrid)
% Ticks inward on all four sides, serif type, no box shadow, grid only on
% explicit request (the brief forbids decorative gridlines).
if nargin < 2, showgrid = false; end
S = figstyle();
set(ax, 'FontName', S.font, 'FontSize', S.fsTick, ...
        'TickDir', 'in', 'TickLength', [0.015 0.015], ...
        'Box', 'on', 'LineWidth', 0.5, 'Layer', 'top', ...
        'XColor', S.col.black, 'YColor', S.col.black);
% set() rather than dot-assignment: on a yyaxis plot ax.YAxis is a 2-element
% array and scalar dot-assignment errors.
set(ax.XAxis, 'LineWidth', 0.5);
set(ax.YAxis, 'LineWidth', 0.5);
% Suppress the interactive toolbar: exportgraphics otherwise warns, and on
% some releases renders it into the raster output.
try, ax.Toolbar.Visible = 'off'; catch, end
try, disableDefaultInteractivity(ax); catch, end
if showgrid
    grid(ax, 'on');
    set(ax, 'GridColor', S.col.lgrey, 'GridAlpha', 0.45, ...
            'MinorGridColor', S.col.lgrey, 'MinorGridAlpha', 0.25);
else
    grid(ax, 'off');
end
set(get(ax, 'XLabel'), 'FontSize', S.fsAxis, 'FontName', S.font);
set(get(ax, 'YLabel'), 'FontSize', S.fsAxis, 'FontName', S.font);
set(get(ax, 'Title'),  'FontSize', S.fsAxis, 'FontName', S.font, ...
                       'FontWeight', 'normal');
end


function panelletter(ax, letter, dx, dy)
% Bold panel letter just OUTSIDE the axes, top-left.
if nargin < 3, dx = -0.16; end
if nargin < 4, dy = 1.06;  end
S = figstyle();
text(ax, dx, dy, ['(' letter ')'], 'Units', 'normalized', ...
     'FontName', S.font, 'FontSize', S.fsPan, 'FontWeight', 'bold', ...
     'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
     'Color', S.col.black);
end


function errbar(ax, x, y, lo, hi, sp, name)
% Series with a 95% CI. `sp` is one of the S.series / S.fam structs.
% A mean without its CI is not publishable when the CI was measured, so this
% is the default way to draw round-2 data.
S = figstyle(); %#ok<NASGU>
x = x(:).'; y = y(:).'; lo = lo(:).'; hi = hi(:).';
neg = max(y - lo, 0); pos = max(hi - y, 0);
he = errorbar(ax, x, y, neg, pos, 'LineStyle', sp.ls, 'Color', sp.c, ...
              'Marker', sp.mk, 'MarkerSize', 3.2, 'MarkerFaceColor', sp.c, ...
              'LineWidth', 1.0, 'CapSize', 2.5);
if nargin >= 7 && ~isempty(name)
    set(he, 'DisplayName', name);
else
    set(he, 'HandleVisibility', 'off');
end
end


function hrefline(ax, yval, label, side)
% Horizontal reference line (thresholds, chance, ceilings) in grey, annotated
% inside the axes so it survives cropping.
if nargin < 4, side = 'left'; end
S = figstyle();
xl = get(ax, 'XLim');
plot(ax, xl, [yval yval], '-', 'Color', S.col.grey, 'LineWidth', 0.6, ...
     'HandleVisibility', 'off');
if ~isempty(label)
    if strcmp(side, 'left')
        tx = xl(1); ha = 'left';
    else
        tx = xl(2); ha = 'right';
    end
    text(ax, tx, yval, [' ' label ' '], 'FontName', S.font, ...
         'FontSize', S.fsAnn, 'Color', S.col.grey, ...
         'HorizontalAlignment', ha, 'VerticalAlignment', 'bottom');
end
set(ax, 'XLim', xl);
end


function d = outdir()
% ONLY deviation from the v3 figstyle.m: the output directory. main_v4.tex has
% both figs_v3 and figs_v4 on its \graphicspath, and figures inherited
% unchanged must NOT be regenerated into figs_v4 -- so v4 output is kept
% strictly separate rather than overwriting the v3 set.
here = fileparts(mfilename('fullpath'));
d = fullfile(here, '..', '..', '..', 'D2NN LLM', 'paper', 'figs_v4');
if ~exist(d, 'dir'), mkdir(d); end
end


function exportfig(f, name)
% Vector PDF for LaTeX + 300 dpi PNG. No resizing: the figure was created at
% final size, so what is exported is what appears on the page.
d = outdir();
exportgraphics(f, fullfile(d, [name '.pdf']), 'ContentType', 'vector', ...
               'BackgroundColor', 'white');
exportgraphics(f, fullfile(d, [name '.png']), 'Resolution', 300, ...
               'BackgroundColor', 'white');
fprintf('[figs] wrote %s.{pdf,png}\n', name);
end
