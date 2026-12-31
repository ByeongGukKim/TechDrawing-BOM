// One selection for the 3D, the sheet and the table: a BOM row, and the single piece when it was clicked in the 3D.
const $ = s => document.querySelector(s), make = (tag, cls = '', text = '') => Object.assign(document.createElement(tag), {className: cls, textContent: text});

// ---------------------------------------------------------------- the drawing sheet
// All places are in pt of the page, y down. `at` = the page point in the middle of the pane, `k` = px per pt.
const sheet = (() => {
    const cv = $('#paper'), ctx = cv.getContext('2d'), page = n => D.pages.find(p => p.n === n);
    const solids = Object.fromEntries(D.parts.map(p => [p.id, p]));
    let now = D.pages[0], at = [0, 0], k = 1, fitted = true, over = false, frame = 0, W = 0, H = 0;
    let marks = {members: [], piece: '', boxes: []}, spots = [], step = -1, drag = null;
    const pictures = new Map(); // page or view -> its decoded picture, for the open page only: one takes 45 MB

    async function load(p) {
        const wanted = [p, ...(over ? D.views.filter(v => v.page === p.n && v.img) : [])];
        for (const [o, bitmap] of pictures) if (o !== p && o.page !== p.n) { bitmap.close(); pictures.delete(o); }
        await Promise.all(wanted.filter(o => !pictures.has(o)).map(async o => {
            const img = new Image();
            img.src = o.img;
            try { await img.decode(); } catch { return; }
            const bitmap = await createImageBitmap(img);
            if (now !== p || pictures.has(o)) return bitmap.close();
            pictures.set(o, bitmap);
            draw();
        }));
    }
    const fitK = () => Math.min((W - 12) / now.size[0], (H - 12) / now.size[1]);
    const draw = () => { frame ||= requestAnimationFrame(render); };
    const toPage = (x, y) => [(x - W / 2) / k + at[0], (y - H / 2) / k + at[1]];

    function render() {
        frame = 0;
        W = cv.clientWidth; H = cv.clientHeight;
        if (!now || !W || !H) return;
        if (fitted) { k = fitK(); at = now.size.map(v => v / 2); }
        const dpr = Math.min(devicePixelRatio || 1, 2), w = Math.round(W * dpr), h = Math.round(H * dpr);
        if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, w, h);
        ctx.setTransform(k * dpr, 0, 0, k * dpr, (W / 2 - at[0] * k) * dpr, (H / 2 - at[1] * k) * dpr);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.fillStyle = '#fff';
        ctx.fillRect(0, 0, ...now.size);
        const paper = pictures.get(now);
        if (paper) {
            ctx.drawImage(paper, 0, 0, ...now.size);
            if (k * dpr * now.size[0] < paper.width * .45) { // thin lines fade when made small: print them twice
                ctx.globalCompositeOperation = 'multiply';
                ctx.drawImage(paper, 0, 0, ...now.size);
                ctx.globalCompositeOperation = 'source-over';
            }
        }
        const views = D.views.filter(v => v.page === now.n);
        if (over) {
            // Small views last: a detail may be drawn inside the box of a larger one.
            const area = v => (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]);
            for (const v of views.filter(v => pictures.has(v)).sort((a, b) => area(b) - area(a))) {
                ctx.save();
                ctx.beginPath();
                ctx.rect(v.box[0] - 8, v.box[1] - 8, v.box[2] - v.box[0] + 16, v.box[3] - v.box[1] + 16);
                ctx.clip();
                ctx.drawImage(pictures.get(v), ...v.crop);
                ctx.restore();
            }
            ctx.font = `700 ${12 / k}px Pretendard,"Malgun Gothic",sans-serif`;
            ctx.fillStyle = '#667085';
            for (const v of views) ctx.fillText(v.id, v.box[0] - 6, v.box[1] - 11);
        }
        for (const s of spots.filter(s => s.page === now.n)) paint(s);
    }

    function paint(s) {
        const [x0, y0, x1, y1] = s.box, r = 10 / k;
        ctx.strokeStyle = s.shown ? '#1668dc' : '#e07400';
        ctx.lineWidth = 2 / k;
        if (s.path) {
            ctx.save();
            if (s.clip) { ctx.beginPath(); ctx.rect(s.clip[0], s.clip[1], s.clip[2] - s.clip[0], s.clip[3] - s.clip[1]); ctx.clip(); }
            ctx.globalCompositeOperation = 'multiply';
            ctx.fillStyle = s.strong ? '#ffa94d' : '#ffd09a';
            ctx.fill(s.path);
            ctx.restore();
            if (s.ring && Math.max(x1 - x0, y1 - y0) * k < 16) { // too small to notice
                ctx.beginPath();
                ctx.arc((x0 + x1) / 2, (y0 + y1) / 2, r, 0, 7);
                ctx.stroke();
            }
        } else if (s.frame) {
            ctx.setLineDash([6 / k, 4 / k]);
            ctx.lineWidth = 1.3 / k;
            ctx.strokeRect(x0 - 5, y0 - 5, x1 - x0 + 10, y1 - y0 + 10);
            ctx.setLineDash([]);
        } else {
            ctx.strokeRect(x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4);
        }
    }

    // The outline of one part in one view: its triangles that face the viewer, put where the check placed the 3D.
    function shape(part, v) {
        const [[ua, us], [va, vs]] = v.axes, [ox, oy, s] = v.place, V = part.verts, T = part.tri;
        const along = (i, a) => a === 0 ? V[i] : a === 1 ? -V[i + 2] : V[i + 1]; // the viewer's axes are X, Z, -Y
        const turn = {0: (a, b) => [a, b], 90: (a, b) => [-b, a], 180: (a, b) => [-a, -b], 270: (a, b) => [b, -a]}[v.turn % 360];
        const pts = [], box = [1e9, 1e9, -1e9, -1e9];
        for (let i = 0; i < V.length; i += 3) {
            const [a, b] = turn(along(i, ua) * us, along(i, va) * vs), x = ox + a * s, y = oy - b * s;
            pts.push(x, y);
            box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y);
        }
        const path = new Path2D();
        for (let i = 0; i < T.length; i += 3) {
            const [a, b, c] = [T[i] * 2, T[i + 1] * 2, T[i + 2] * 2];
            if ((pts[b] - pts[a]) * (pts[c + 1] - pts[a + 1]) - (pts[b + 1] - pts[a + 1]) * (pts[c] - pts[a]) >= -1e-9) continue;
            path.moveTo(pts[a], pts[a + 1]); path.lineTo(pts[b], pts[b + 1]); path.lineTo(pts[c], pts[c + 1]); path.closePath();
        }
        const cut = (lo, hi, a, b) => [Math.min(Math.max(lo, a), b), Math.max(Math.min(hi, b), a)];
        if (v.detail) {
            [box[0], box[2]] = cut(box[0], box[2], v.box[0], v.box[2]);
            [box[1], box[3]] = cut(box[1], box[3], v.box[1], v.box[3]);
        }
        return {page: v.page, box, path, clip: v.detail ? v.box : null, view: v};
    }

    function mark(members, piece = '', boxes = []) {
        spots = []; step = -1;
        const few = members.length <= 12, main = D.best[piece || members.find(m => D.best[m])];
        for (const v of D.views) {
            if (v.place && v.axes) for (const m of members) {
                if (solids[m] && (v.parts[m] || D.best[m] === v.id))
                    spots.push({...shape(solids[m], v), member: m, seen: v.parts[m]?.[0] ?? 0, strong: !piece || m === piece, ring: few || m === piece});
            }
            if (v.id === main) spots.push({page: v.page, box: v.box, frame: true, view: v});
        }
        const texts = new Map([...members.flatMap(m => D.marks[m] ?? []), ...boxes].map(b => [b.join(), b]));
        for (const [n, ...box] of texts.values()) spots.push({page: n, box, text: true});
        marks = {members, piece, main, boxes};
        const places = goals();
        $('#find').disabled = !places.length;
        label(places);
        draw();
    }
    const label = places => $('#find').textContent = '도면에서 찾기' + (places.length > 1 ? ` ${Math.max(step, 0) + 1}/${places.length}` : '');

    // Where to look, the best place first: one per view that shows the part, else the texts about it.
    function goals() {
        const views = new Map();
        for (const s of spots.filter(s => s.path && (!marks.piece || s.member === marks.piece))) {
            const g = views.get(s.view.id) ?? {page: s.page, box: [...s.box], view: s.view, seen: 0};
            g.box = [0, 1, 2, 3].map(i => Math[i < 2 ? 'min' : 'max'](g.box[i], s.box[i]));
            g.seen += s.seen;
            views.set(s.view.id, g);
        }
        const list = [...views.values()].sort((a, b) => (b.view.id === marks.main) - (a.view.id === marks.main) || b.seen - a.seen);
        if (list.length) return list;
        return spots.filter(s => s.frame || s.text).map(s => ({page: s.page, box: s.box, view: s.view}));
    }
    function find(next = true) {
        const places = goals();
        if (!places.length) return;
        step = next ? (step + 1) % places.length : 0;
        const g = places[step], [x0, y0, x1, y1] = g.box, size = Math.max(x1 - x0, y1 - y0);
        const pad = Math.max(60, size * .7), wide = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
        // never wider than the view itself
        go(g.page, g.view ? wide.map((c, i) => i < 2 ? Math.max(c, Math.min(g.view.box[i] - 25, g.box[i])) : Math.min(c, Math.max(g.view.box[i] + 25, g.box[i]))) : wide);
        label(places);
    }
    const seen = () => {
        const [a, b] = toPage(0, 0), [c, d] = toPage(W, H);
        return spots.some(s => s.page === now?.n && !s.frame && s.box[2] > a && s.box[0] < c && s.box[3] > b && s.box[1] < d);
    };
    // Shows a box of a page; without one the whole page.
    function go(n, box) {
        const p = page(n);
        if (!p) return;
        const other = p !== now;
        now = p;
        W = cv.clientWidth; H = cv.clientHeight;
        fitted = !box;
        if (box) {
            k = Math.max(fitK(), Math.min(5, W / (box[2] - box[0]), H / (box[3] - box[1])));
            at = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
        }
        for (const b of $('#pages').children) b.setAttribute('aria-pressed', +b.dataset.n === p.n);
        if (other || !pictures.has(p)) load(p);
        draw();
    }
    function zoom(f, x = W / 2, y = H / 2) {
        const [a, b] = toPage(x, y), low = fitK() * .7;
        k = Math.max(low, Math.min(24, k * f));
        at = [a - (x - W / 2) / k, b - (y - H / 2) / k];
        fitted = false;
        draw();
    }
    function pan(x, y) {
        at = [0, 1].map(i => Math.max(0, Math.min(now.size[i], at[i] - [x, y][i] / k)));
        fitted = false;
        draw();
    }
    function overlay(on) {
        over = on;
        $('#over').setAttribute('aria-pressed', on);
        $('#plain').setAttribute('aria-pressed', !on);
        $('#legend').hidden = !on;
        if (now) load(now);
    }

    if (D.pages.length > 1) for (const p of D.pages) {
        const b = make('button', '', p.n);
        b.dataset.n = p.n;
        b.setAttribute('aria-label', p.n + '쪽');
        b.onclick = () => go(p.n);
        $('#pages').append(b);
    }
    $('#sheet .none').hidden = !!now;
    $('#name').textContent = D.title ?? '';
    $('#over').disabled = !D.views.some(v => v.img);
    $('#over').onclick = () => overlay(true);
    $('#plain').onclick = () => overlay(false);
    $('#fit').onclick = () => { fitted = true; draw(); };
    $('#less').onclick = () => now && zoom(1 / 1.4);
    $('#more').onclick = () => now && zoom(1.4);
    $('#find').onclick = () => find();
    $('#find').disabled = true;
    if (now) {
        cv.onpointerdown = e => { cv.setPointerCapture(e.pointerId); drag = [e.clientX, e.clientY]; };
        cv.onpointermove = e => { if (drag) { pan(e.clientX - drag[0], e.clientY - drag[1]); drag = [e.clientX, e.clientY]; } };
        cv.onpointerup = cv.onpointercancel = () => drag = null;
        cv.ondblclick = e => zoom(2, e.offsetX, e.offsetY);
        cv.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(-Math.max(-150, Math.min(150, e.deltaY)) * .0022), e.offsetX, e.offsetY); }, {passive: false});
        cv.onkeydown = e => {
            const d = {ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60]}[e.key];
            if (d) pan(...d);
            else if (e.key === '+' || e.key === '=') zoom(1.4);
            else if (e.key === '-') zoom(1 / 1.4);
            else if (e.key === '0') { fitted = true; draw(); }
            else return;
            e.preventDefault();
        };
        new ResizeObserver(draw).observe(cv);
        go(now.n);
    }
    overlay(false);
    // Goes to a view and frames it.
    function show(id) {
        const v = D.views.find(v => v.id === id);
        if (!v) return;
        spots.push({page: v.page, box: v.box, frame: true, shown: true});
        go(v.page, v.box.map((c, i) => c + (i < 2 ? -30 : 30)));
    }
    return {mark, find, overlay, go, seen, show,
        get state() { return {page: now?.n, k, at, over, spots, ready: pictures.has(now)}; }};
})();

// ---------------------------------------------------------------- 3D, things to look at and the table
function compare() {
    const kindOf = Object.fromEntries(D.parts.map(p => [p.id, p.kind])), rows = [], items = [];
    const rowOf = m => D.rows.findIndex(r => r.members.includes(m));
    let on = -1, piece = '';
    const scene = D.parts.length ? viewer({parentElement: $('#model'), data: D, onpick: (kind, id) => {
        const m = id ?? D.parts.find(p => p.kind === kind)?.id;
        choose(kind < 0 ? -1 : rowOf(m), id ?? '', true);
    }}) : null;
    $('#model .none').hidden = !!scene;
    if (!scene) $('#model .scene').remove();

    function choose(row, one = '', from3d = false) {
        on = row; piece = one;
        const members = D.rows[row]?.members ?? [];
        rows.forEach((tr, i) => { tr.classList.toggle('on', i === row); tr.setAttribute('aria-selected', i === row); });
        items.forEach(b => b.classList.remove('active'));
        reveal();
        if (!from3d) scene?.select(kindOf[members.find(m => m in kindOf)] ?? -1, one || null);
        sheet.mark(members, one);
        if (row >= 0 && !sheet.seen()) sheet.find(false);
    }

    // The picked row in sight, from its first line when it is long.
    function reveal() {
        const tr = rows[on], box = $('#bom > div'), head = $('thead').offsetHeight;
        if (!tr) return;
        const top = tr.offsetTop - head, room = box.clientHeight - head;
        if (top < box.scrollTop || tr.offsetHeight > room) box.scrollTop = top;
        else if (top + tr.offsetHeight > box.scrollTop + room) box.scrollTop = top + tr.offsetHeight - room;
    }

    function look() {
        const box = $('#look');
        if (!D.issues.length) {
            box.className = 'calm';
            box.textContent = D.failed ? '분석에 실패한 도면입니다.' : '확인할 것이 없습니다.';
            return;
        }
        const head = make('header'), title = make('h2', '', '확인할 것 '), list = make('ul'), more = make('button', '', '모두 보기');
        title.append(make('span', 'count', D.issues.length + '건'));
        head.append(title, more);
        for (const s of D.issues) {
            const li = make('li'), live = s.members.some(m => rowOf(m) >= 0) || s.view || s.at.length, b = make(live ? 'button' : 'div');
            b.append(make('b', '', s.label || '도면'), make('span', '', s.text));
            b.title = s.full;
            if (live) {
                b.onclick = () => {
                    const row = s.members.map(rowOf).find(i => i >= 0) ?? -1;
                    choose(row, s.members.length === 1 && row >= 0 && D.rows[row].members.length > 1 ? s.members[0] : '');
                    if (s.at.length) { sheet.mark([], '', s.at); if (!sheet.seen()) sheet.find(false); }
                    if (s.view) { sheet.show(s.view); sheet.overlay(true); }
                    b.classList.add('active');
                };
                items.push(b);
            }
            li.append(b);
            list.append(li);
        }
        more.onclick = () => {
            const open = box.classList.toggle('open');
            more.textContent = open ? '줄이기' : '모두 보기';
            if (open && $('#bom').classList.contains('tall')) $('#tall').click(); // room for one of them only
        };
        box.append(head, list);
        new ResizeObserver(() => more.hidden = !box.classList.contains('open') && list.scrollHeight <= list.clientHeight + 1).observe(list);
    }

    function table() {
        for (const [i, r] of D.rows.entries()) {
            const tr = make('tr'), dot = make('i');
            dot.style.background = `color-mix(in srgb,#${r.color} 78%,#fff)`; // as soft as in the 3D
            tr.append(make('td'), ...[r.id, r.name, r.spec, r.mach, r.mat].map(v => make('td', '', v)), make('td', 'n', r.n), make('td', 'n', r.total), make('td', '', r.check));
            tr.firstChild.append(dot);
            for (const td of tr.children) if (td.textContent) td.title = td.textContent;
            tr.tabIndex = 0;
            tr.onclick = () => choose(on === i && !piece ? -1 : i);
            tr.onkeydown = e => {
                if (e.key === 'Enter' || e.key === ' ') tr.onclick();
                else if (e.key === 'ArrowDown') rows[i + 1]?.focus();
                else if (e.key === 'ArrowUp') rows[i - 1]?.focus();
                else return;
                e.preventDefault();
            };
            rows.push(tr);
        }
        $('#bom tbody').append(...rows);
        const count = D.rows.reduce((n, r) => n + r.members.length, 0);
        $('#sum').textContent = D.rows.length ? `부품 ${D.rows.length}종 · ${count}개 (완성품 1개, 용접 전)` : '부품이 없습니다.';
        $('#tall').onclick = e => {
            const tall = $('#bom').classList.toggle('tall');
            e.target.setAttribute('aria-pressed', tall);
            e.target.textContent = tall ? '표 작게' : '표 크게';
            if (tall && $('#look').classList.contains('open')) $('#look header button').click();
            reveal();
        };
    }

    function divider() {
        const bar = $('#divider'), panes = $('#panes');
        const keep = v => { try { sessionStorage.setItem('compare-left', v); } catch { /* a frame may not keep anything */ } };
        const set = v => {
            v = Math.max(20, Math.min(80, v));
            panes.style.setProperty('--left', v + 'fr');
            panes.style.setProperty('--right', 100 - v + 'fr');
            bar.setAttribute('aria-valuenow', Math.round(v));
            keep(v);
        };
        let left = 50;
        try { left = +sessionStorage.getItem('compare-left') || 50; } catch { /* same */ }
        set(left);
        bar.onpointerdown = e => { bar.setPointerCapture(e.pointerId); bar.onpointermove = e => set((e.clientX - panes.offsetLeft) / panes.clientWidth * 100); };
        bar.onpointerup = bar.onpointercancel = () => bar.onpointermove = null;
        bar.ondblclick = () => set(50);
        bar.onkeydown = e => {
            const d = {ArrowLeft: -4, ArrowRight: 4}[e.key];
            if (d) { set(+bar.getAttribute('aria-valuenow') + d); e.preventDefault(); }
        };
    }

    look();
    table();
    divider();
    addEventListener('keydown', e => { if (e.key === 'Escape') choose(-1); });
    if (D.pick) requestAnimationFrame(() => choose(...D.pick));
    window.compare = {choose, get on() { return on; }, get piece() { return piece; }};
}

if (D.rows) compare();
else requestAnimationFrame(() => { sheet.mark(D.members); sheet.find(false); });
window.sheet = sheet;
