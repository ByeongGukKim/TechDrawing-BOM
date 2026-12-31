export default function({
    parentElement,
    data,
    onpick
}) {
    // `onpick(kind, part id or null)` is told what the user picks here; the returned function cleans up and has select().
    const $ = s => parentElement.querySelector('#' + s),
        cv = $('cv'),
        ctx = cv.getContext('2d'),
        list = $('list');
    list.replaceChildren();
    const parts = data.parts.map(p => ({
        ...p
    }));
    $('range').value = 0;
    // Identical parts share one kind. `picked` is the single piece that was clicked.
    const kinds = [];
    parts.forEach((p, i) => (kinds[p.kind] ??= []).push(i));
    let selected = -1,
        picked = -1,
        solo = false,
        inside = false,
        theta = -.57,
        phi = .38,
        zoom = 1,
        px = 0,
        py = 0,
        spread = 0,
        mode = 'iso',
        frame = 0,
        drag = null;
    const views = {
        iso: [-.57, .38],
        front: [0, 0],
        back: [Math.PI, 0],
        side: [Math.PI / 2, 0],
        top: [0, Math.PI / 2]
    };

    const opened = parts.map((p, i) => p.move[2] > 0 ? i : -1).filter(i => i >= 0);
    $('count').textContent = '부품 ' + kinds.length + '종 · ' + parts.length + '개';
    $('cut').disabled = !opened.length || opened.length === parts.length;
    const buttons = kinds.map((members, k) => {
        const p = parts[members[0]],
            b = document.createElement('button'),
            swatch = document.createElement('i'),
            id = document.createElement('span'),
            count = document.createElement('em');
        b.className = 'part';
        swatch.style.background = `color-mix(in srgb,#${p.color} 78%,#fff)`; // as soft as in the 3D
        id.textContent = p.code;
        count.textContent = '×' + members.length;
        b.append(swatch, id, document.createTextNode(p.name), count);
        b.onclick = () => pick(k);
        list.append(b);
        return b;
    });
    parts.forEach(p => {
        let v = p.verts,
            f = p.tri;
        p.rgb = [0, 2, 4].map(a => parseInt(p.color.slice(a, a + 2), 16) * .78 + 56);
        p.points = new Float32Array(v.length);
        p.light = [];
        for (let k = 0; k < f.length; k += 3) {
            let a = 3 * f[k],
                b = 3 * f[k + 1],
                c = 3 * f[k + 2],
                u = v[b] - v[a],
                l = v[b + 1] - v[a + 1],
                m = v[b + 2] - v[a + 2],
                s = v[c] - v[a],
                t = v[c + 1] - v[a + 1],
                r = v[c + 2] - v[a + 2];
            let x = l * r - m * t,
                y = m * s - u * r,
                z = u * t - l * s,
                L = Math.hypot(x, y, z) || 1;
            p.light.push([x / L, y / L, z / L]);
        }
    });

    function changeCam(m) {
        mode = m;
        [theta, phi] = views[m];
        zoom = 1;
        px = py = 0;
        draw()
    }

    function select(k, i = -1) {
        if (k >= 0) buttons[k].scrollIntoView({
            block: 'nearest',
            container: 'nearest'
        });
        if (solo && k !== selected) {
            zoom = 1;
            px = py = 0
        }
        selected = k;
        picked = i;
        if (k < 0) solo = false;
        if (inside && k >= 0 && kinds[k].some(n => opened.includes(n))) inside = false;
        draw()
    }

    function pick(k, i = -1) {
        select(k, i);
        onpick?.(k, i < 0 ? null : parts[i].id)
    }

    function setSpread(v) {
        spread = v / 100;
        $('range').value = v;
        solo = false;
        px = py = 0;
        zoom = 1;
        draw()
    }

    function reset() {
        inside = false;
        pick(-1);
        setSpread(0);
        changeCam('iso')
    }

    function scale(k) {
        zoom = Math.max(.38, Math.min(9, zoom * k));
        draw()
    }
    parentElement.querySelectorAll('[data-cam]').forEach(b => b.onclick = () => changeCam(b.dataset.cam));
    $('clear').onclick = () => {
        inside = false;
        pick(-1)
    };
    $('reset').onclick = reset;
    $('cut').onclick = () => {
        inside = !inside;
        pick(-1)
    };
    $('join').onclick = () => {
        inside = false;
        setSpread(0)
    };
    $('split').onclick = () => {
        inside = false;
        setSpread(100)
    };
    $('range').oninput = e => setSpread(+e.target.value);
    $('solo').onclick = () => {
        solo = !solo;
        inside = false;
        zoom = 1;
        px = py = 0;
        draw()
    };
    $('minus').onclick = () => scale(.8);
    $('plus').onclick = () => scale(1.25);

    function visible(i) {
        return solo ? parts[i].kind === selected : !(inside && opened.includes(i))
    }

    function draw() {
        if (!frame) frame = requestAnimationFrame(render)
    }
    // Rasterize triangles with a depth buffer and a matching face-picking buffer.
    let ids, zbuf, ghost, pixels, im, W, H;

    function render() {
        frame = 0;
        const members = kinds[selected],
            target = members && parts[picked < 0 ? members[0] : picked];
        $('title').textContent = target ? [target.code, target.name, members.length + '개'].filter(Boolean).join(' · ') : inside ? '내부 구조 · 앞쪽 부품 숨김' : parts.length === 1 ? parts[0].name : '부품 ' + kinds.length + '종 · ' + parts.length + '개';
        $('desc').textContent = target ? (members.length > 1 ? '위치 ' + (picked < 0 ? target.members ?? members.map(n => parts[n].id).join(', ') : target.id) + ' · ' : '') + target.note : parts.length > 1 ? '부품을 누르면 이름과 규격이 나옵니다.' : parts[0]?.note ?? '';
        $('solo').disabled = !target;
        $('pic').hidden = !target?.image;
        if (target?.image && $('pic').src !== target.image) $('pic').src = target.image;
        $('solo').textContent = solo ? '조립 위치 보기' : '선택 부품만 보기';
        $('mode').textContent = (solo ? '단독 보기' : inside ? '내부 보기' : spread ? '분해 보기' : '조립 상태') + ' · ' + Math.round(zoom * 100) + '%';
        $('pct').textContent = Math.round(spread * 100) + '%';
        $('join').classList.toggle('active', spread === 0 && !solo);
        $('split').classList.toggle('active', spread > 0 && !solo);
        $('cut').classList.toggle('active', inside);
        parentElement.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', mode === b.dataset.cam));
        buttons.forEach((b, k) => {
            b.classList.toggle('active', k === selected);
            b.classList.toggle('off', !kinds[k].some(visible));
        });
        let dpr = Math.min(1.65, Math.max(1.3, devicePixelRatio), Math.sqrt(1550000 / (cv.clientWidth * cv.clientHeight)));
        let w = Math.round(cv.clientWidth * dpr),
            h = Math.round(cv.clientHeight * dpr);
        if (!w || !h) return;
        if (w !== W || h !== H) {
            W = cv.width = w;
            H = cv.height = h;
            im = ctx.createImageData(w, h);
            pixels = im.data;
            ids = new Int16Array(w * h);
            ghost = new Uint8Array(w * h);
            zbuf = new Float32Array(w * h)
        }
        ids.fill(-1);
        ghost.fill(0);
        zbuf.fill(-1e9);
        pixels.fill(0);
        let ca = Math.cos(theta),
            sa = Math.sin(theta),
            cb = Math.cos(phi),
            sb = Math.sin(phi),
            minx = Infinity,
            miny = Infinity,
            maxx = -Infinity,
            maxy = -Infinity;
        for (let i = 0; i < parts.length; i++) {
            let p = parts[i],
                v = p.verts,
                a = p.points,
                m = p.move;
            if (!visible(i)) continue;
            for (let k = 0; k < v.length; k += 3) {
                let x = v[k] + spread * m[0],
                    y = v[k + 1] + spread * m[1],
                    z = v[k + 2] + spread * m[2],
                    q = sa * x + ca * z;
                let u = a[k] = x * ca - z * sa,
                    r = a[k + 1] = q * sb - y * cb;
                a[k + 2] = q * cb + y * sb;
                minx = Math.min(minx, u);
                maxx = Math.max(maxx, u);
                miny = Math.min(miny, r);
                maxy = Math.max(maxy, r);
            }
        }
        let unit = Math.min((W - 60 * dpr) / (maxx - minx), (H - 78 * dpr) / (maxy - miny)) * zoom,
            tx = (W - unit * (maxx + minx)) * .5 + px * dpr,
            ty = (H - unit * (maxy + miny)) * .5 + py * dpr;
        // The lit parts come last, so what hides them is known and they can shine through it.
        const order = [...parts.keys()].filter(visible).sort((a, b) => (parts[a].kind === selected) - (parts[b].kind === selected));
        for (const i of order) {
            let p = parts[i],
                a = p.points,
                t = p.tri,
                col = selected === p.kind ? [250, 142, 36] : p.rgb;
            for (let k = 0; k < a.length; k += 3) {
                a[k] = a[k] * unit + tx;
                a[k + 1] = a[k + 1] * unit + ty
            }
            for (let k = 0; k < t.length; k += 3) {
                let j = t[k] * 3,
                    b = t[k + 1] * 3,
                    c = t[k + 2] * 3,
                    x = a[j],
                    y = a[j + 1],
                    z = a[j + 2],
                    u = a[b] - x,
                    v = a[b + 1] - y,
                    s = a[c] - x,
                    r = a[c + 1] - y,
                    A = u * r - v * s;
                if (A >= -1e-6) continue;
                let left = Math.max(0, Math.ceil(Math.min(x, a[b], a[c]))),
                    right = Math.min(W - 1, Math.floor(Math.max(x, a[b], a[c]))),
                    top = Math.max(0, Math.ceil(Math.min(y, a[b + 1], a[c + 1]))),
                    end = Math.min(H - 1, Math.floor(Math.max(y, a[b + 1], a[c + 1])));
                let [nx, ny, nz] = p.light[k / 3], q = nx * sa + nz * ca, front = q * cb + ny * sb, up = ny * cb - q * sb, side = nx * ca - nz * sa;
                let l = .68 + .41 * Math.max(0, front * .68 + up * .65 - side * .34) + .09 * up,
                    shine = 32 * Math.pow(Math.max(0, front * .945 + up * .304 - side * .12), 16),
                    f = target && p.kind !== selected ? .31 : 1;
                let red = (col[0] * l + shine) * f + 207 * (1 - f),
                    green = (col[1] * l + shine) * f + 221 * (1 - f),
                    blue = (col[2] * l + shine) * f + 234 * (1 - f);
                for (let Y = top; Y <= end; Y++) {
                    let P = ((left - x) * r - (Y - y) * s) / A,
                        Q = ((Y - y) * u - (left - x) * v) / A;
                    for (let X = left, idx = Y * W + left; X <= right; X++, idx++, P += r / A, Q -= v / A) {
                        if (P < -.00001 || Q < -.00001 || P + Q > 1.00001) continue;
                        let zz = z + P * (a[b + 2] - z) + Q * (a[c + 2] - z);
                        if (zz < zbuf[idx]) {
                            if (p.kind === selected) ghost[idx] = 1;
                            continue
                        }
                        zbuf[idx] = zz;
                        ids[idx] = i;
                        let n = idx * 4;
                        pixels[n] = red;
                        pixels[n + 1] = green;
                        pixels[n + 2] = blue;
                        pixels[n + 3] = 255;
                    }
                }
            }
        }
        let lit = 0;
        for (let j = W + 1; j < W * H - W - 1; j++) {
            if (ids[j] < 0) continue;
            if (ghost[j] || parts[ids[j]].kind === selected) lit++;
            if (ghost[j] && parts[ids[j]].kind !== selected) {
                pixels[j * 4] = pixels[j * 4] * .55 + 112;
                pixels[j * 4 + 1] = pixels[j * 4 + 1] * .55 + 64;
                pixels[j * 4 + 2] = pixels[j * 4 + 2] * .55 + 16
            }
            let edge = ids[j] !== ids[j + 1] || ids[j] !== ids[j + W] || ids[j] !== ids[j - 1] || ids[j] !== ids[j - W];
            let diff = Math.max(Math.abs(zbuf[j] - zbuf[j + 1]), Math.abs(zbuf[j] - zbuf[j + W]));
            if (edge || diff * unit > 7) {
                let n = j * 4,
                    fac = parts[ids[j]].kind === selected ? .64 : edge ? .6 : .78;
                pixels[n] *= fac;
                pixels[n + 1] *= fac;
                pixels[n + 2] *= fac;
            }
        }
        ctx.putImageData(im, 0, 0);
        if (target && lit < 80 && members.length <= 12) { // too small to notice
            ctx.strokeStyle = '#e07400';
            ctx.lineWidth = 2 * dpr;
            for (const p of members.filter(visible).map(n => parts[n])) {
                let [x0, y0, x1, y1] = [W, H, 0, 0];
                for (let k = 0; k < p.points.length; k += 3) {
                    x0 = Math.min(x0, p.points[k]);
                    x1 = Math.max(x1, p.points[k]);
                    y0 = Math.min(y0, p.points[k + 1]);
                    y1 = Math.max(y1, p.points[k + 1])
                }
                ctx.beginPath();
                ctx.arc((x0 + x1) / 2, (y0 + y1) / 2, 11 * dpr, 0, 7);
                ctx.stroke()
            }
        }
    }
    cv.onpointerdown = e => {
        cv.setPointerCapture(e.pointerId);
        drag = {
            x: e.clientX,
            y: e.clientY,
            theta,
            phi,
            px,
            py,
            pan: e.shiftKey || e.button === 2,
            moved: false
        }
    };
    cv.onpointermove = e => {
        if (!drag) return;
        let dx = e.clientX - drag.x,
            dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (!drag.moved) return;
        if (drag.pan) {
            px = drag.px + dx;
            py = drag.py + dy
        } else {
            mode = '';
            theta = drag.theta - dx * .009;
            phi = Math.max(-1.57, Math.min(1.57, drag.phi + dy * .009))
        }
        draw()
    };
    cv.onpointerup = e => {
        if (drag && !drag.moved && ids) {
            let b = cv.getBoundingClientRect(),
                n = ids[Math.floor((e.clientY - b.y) * H / b.height) * W + Math.floor((e.clientX - b.x) * W / b.width)];
            if (!(n >= 0) || n === picked) pick(-1);
            else pick(parts[n].kind, n)
        }
        drag = null
    };
    cv.onpointercancel = () => drag = null;
    cv.oncontextmenu = e => e.preventDefault();
    cv.onwheel = e => {
        e.preventDefault();
        scale(Math.exp(-Math.max(-150, Math.min(e.deltaY, 150)) * .0014))
    };
    const observer = new ResizeObserver(draw);
    observer.observe(cv);
    draw();
    return Object.assign(() => {
        observer.disconnect();
        cancelAnimationFrame(frame)
    }, {
        select: (k, id = null) => select(k, id === null ? -1 : parts.findIndex(p => p.id === id))
    })
}
