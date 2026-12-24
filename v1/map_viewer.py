"""Browser-local zoom and pan for the vector drawing map."""
import base64

import streamlit as st


_HTML = """
<section class="viewer">
  <div class="tools">
    <button class="minus" aria-label="축소">−</button>
    <output aria-live="polite">100%</output>
    <button class="plus" aria-label="확대">+</button>
    <button class="fit">전체 맞춤</button>
    <small>더블클릭으로 확대 · 드래그로 이동 · <span class="wheel">Ctrl + 휠</span>로 배율 조절</small>
    <button class="full">전체 화면</button>
  </div>
  <div class="viewport" tabindex="0" title="더블클릭으로 확대 · 드래그로 이동 · Ctrl + 휠로 배율 조절" aria-label="부품 위치도. 더하기와 빼기로 확대 및 축소, 방향키로 이동, 0으로 전체 맞춤">
    <div class="drawing" role="img" aria-label="부품 위치도"></div>
  </div>
</section>
"""

_CSS = """
.viewer {overflow:hidden; container-type:inline-size; background:white; color:#132440; font-family:'Segoe UI','Malgun Gothic',sans-serif}
.tools {display:flex; align-items:center; justify-content:flex-end; flex-wrap:wrap; gap:5px;
        min-height:55px; margin-bottom:9px; padding-right:112px; border-bottom:1px solid #e3eaf3}
button {background:transparent; color:inherit; font:inherit; font-size:13px; font-weight:600;
        border:0; border-radius:6px; min-width:30px; height:32px; padding:0 8px; cursor:pointer}
button:disabled {opacity:.4;cursor:default}
button:hover:not(:disabled) {background:#edf3ff;color:#225ae4}
.minus,.plus {font-size:20px}
output {width:54px; text-align:center; font-size:14px; font-weight:600; font-variant-numeric:tabular-nums}
small {display:none; font-size:13px; color:#586b84}
.viewer:fullscreen .tools {padding:0 12px}
.viewer:fullscreen small {display:inline; margin-right:auto}
@container (max-width:719.98px) {.tools {padding-right:0;justify-content:center;min-height:41px}}
@container (max-width:720px) {.viewer:fullscreen small {display:none}}
.viewport {position:relative; background:white; overflow:hidden; user-select:none; -webkit-user-select:none; -webkit-user-drag:none; width:100%;
           aspect-ratio:3; min-height:180px; max-height:clamp(270px,28vh,420px); cursor:zoom-in; touch-action:pan-y}
.viewport:focus-visible {outline:2px solid #2874cf;outline-offset:-2px}
.viewport.zoomed {cursor:grab;touch-action:none}
.viewport.drag {cursor:grabbing}
.drawing {position:absolute; pointer-events:none; -webkit-user-drag:none;
          background-repeat:no-repeat; background-size:100% 100%}
.viewer:fullscreen {display:flex; flex-direction:column; border:0; border-radius:0}
.viewer:fullscreen .viewport {flex:1; max-height:none; min-height:0; aspect-ratio:auto!important}

"""

_JS = """
export default function({parentElement, data}) {
    const get = selector => parentElement.querySelector(selector);
    const viewer = get('.viewer'), pane = get('.viewport'), image = get('.drawing');
    const max = 12;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const events = new AbortController();
    const on = (node, type, fn, options={}) =>
        node.addEventListener(type, fn, {...options, signal:events.signal});

    // Keep the focal point in drawing coordinates, even on fullscreen resize.
    const state = viewer.viewState ??= {zoom:1, cx:0.5, cy:0.5};
    let ratio=3, width=0, height=0, drag=null;
    function position() {
        const w=pane.clientWidth, h=pane.clientHeight;
        if (!w || !h) return;
        width=Math.min(w,h*ratio)*state.zoom;
        height=width/ratio;
        const dx=Math.min(w/width,1)/2, dy=Math.min(h/height,1)/2;
        state.cx=clamp(state.cx,dx,1-dx);
        state.cy=clamp(state.cy,dy,1-dy);
        // Change the actual SVG viewport so the browser redraws fine strokes.
        Object.assign(image.style,{width:width+'px',height:height+'px',
            left:(w/2-state.cx*width)+'px',top:(h/2-state.cy*height)+'px'});
    }
    function render() {
        position();
        pane.classList.toggle('zoomed',state.zoom>1);
        get('output').textContent=Math.round(state.zoom*100)+'%';
        get('.minus').disabled=state.zoom===1;
        get('.plus').disabled=state.zoom===max;
        const full=viewer.matches(':fullscreen');
        get('.full').textContent=full?'전체 화면 종료':'전체 화면';
        get('.wheel').textContent=full?'휠':'Ctrl + 휠';
    }
    function zoom(value, e) {
        if (!width) return;
        const next=clamp(value,1,max);
        if (e) {
            const rect=pane.getBoundingClientRect();
            const factor=1-state.zoom/next;
            state.cx+=(e.clientX-rect.left-rect.width/2)/width*factor;
            state.cy+=(e.clientY-rect.top-rect.height/2)/height*factor;
        }
        state.zoom=next;
        render();
    }
    on(get('.plus'),'click',()=>zoom(state.zoom*1.5));
    on(get('.minus'),'click',()=>zoom(state.zoom/1.5));
    on(get('.fit'),'click',()=>zoom(1));
    on(pane,'dblclick',e=>zoom(state.zoom===max?1:state.zoom*2,e));
    on(pane,'wheel',e=>{
        if (!viewer.matches(':fullscreen') && !e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        e.stopPropagation();
        const unit=e.deltaMode===1 ? 16 : e.deltaMode===2 ? pane.clientHeight : 1;
        zoom(state.zoom*Math.exp(-clamp(e.deltaY*unit,-120,120)*.003),e);
    },{passive:false});

    // A background layer cannot be picked up as a native image drag.
    on(pane,'dragstart',e=>e.preventDefault(),{capture:true});
    on(pane,'selectstart',e=>e.preventDefault());
    function endDrag(e) {
        if (!drag || (e.pointerId!=null && drag.id!==e.pointerId)) return;
        const id=drag.id;
        drag=null;
        pane.classList.remove('drag');
        if (pane.hasPointerCapture(id)) pane.releasePointerCapture(id);
    }
    on(pane,'pointerdown',e=>{
        if (!e.isPrimary || e.button!==0 || !width) return;
        e.preventDefault();
        pane.focus({preventScroll:true});
        if (state.zoom===1) return;
        pane.setPointerCapture(e.pointerId);
        drag={id:e.pointerId,x:e.clientX,y:e.clientY};
        pane.classList.add('drag');
    });
    on(pane,'pointermove',e=>{
        if (drag?.id!==e.pointerId) return;
        if (!(e.buttons & 1)) return endDrag(e);
        e.preventDefault();
        state.cx-=(e.clientX-drag.x)/width;
        state.cy-=(e.clientY-drag.y)/height;
        drag.x=e.clientX;
        drag.y=e.clientY;
        position();
    });
    for (const event of ['pointerup','pointercancel','lostpointercapture']) on(pane,event,endDrag);
    on(window,'blur',endDrag);
    on(viewer,'fullscreenchange',e=>{endDrag(e);render()});
    on(pane,'keydown',e=>{
        if (!width) return;
        switch (e.key) {
            case '+': case '=': zoom(state.zoom*1.5); break;
            case '-': zoom(state.zoom/1.5); break;
            case '0': zoom(1); break;
            case 'ArrowLeft': state.cx-=70/width; break;
            case 'ArrowRight': state.cx+=70/width; break;
            case 'ArrowUp': state.cy-=70/height; break;
            case 'ArrowDown': state.cy+=70/height; break;
            default: return;
        }
        e.preventDefault();
        render();
    });
    get('.full').hidden=!document.fullscreenEnabled;
    on(get('.full'),'click',async()=>{
        if (viewer.matches(':fullscreen')) await document.exitFullscreen();
        else await viewer.requestFullscreen();
    });
    const resize=new ResizeObserver(render);
    resize.observe(pane);
    const source=new Image();
    function loaded() {
        if (!source.naturalHeight) return;
        image.style.backgroundImage='url("'+data.src+'")';
        ratio=source.naturalWidth/source.naturalHeight;
        pane.style.aspectRatio=String(ratio);
        render();
    }
    on(source,'load',loaded);
    source.src=data.src;
    return ()=>{endDrag({});resize.disconnect();events.abort()};
}
"""

_viewer = st.components.v2.component("bom_map_viewer", html=_HTML, css=_CSS, js=_JS)


def show_map(image, key):
    # Use an image URL rather than inserting PDF-derived SVG markup into the DOM.
    if image.startswith("<svg"):
        image = "data:image/svg+xml;base64," + base64.b64encode(image.encode("utf8")).decode("ascii")
    _viewer(data={"src":image}, key=key)
