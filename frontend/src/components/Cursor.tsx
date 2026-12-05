import { useEffect } from "react";

export function Cursor() {
  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const coarse = window.matchMedia("(pointer: coarse)").matches;
    if (reduce || coarse) return;

    const dot = document.createElement("div");
    dot.className = "site-cursor-dot";
    const ring = document.createElement("div");
    ring.className = "site-cursor-ring";
    const label = document.createElement("span");
    ring.appendChild(label);
    document.body.append(dot, ring);

    let x = window.innerWidth / 2;
    let y = window.innerHeight / 2;
    let rx = x;
    let ry = y;
    let hot = false;
    let raf = 0;

    const onMove = (e: PointerEvent) => {
      x = e.clientX;
      y = e.clientY;
      const el = (e.target as HTMLElement | null)?.closest?.("[data-cursor]") as HTMLElement | null;
      const next = Boolean(el);
      if (next !== hot) {
        hot = next;
        ring.classList.toggle("is-hot", hot);
        ring.style.transform = `translate3d(${rx}px,${ry}px,0) scale(${hot ? 2.2 : 1})`;
        label.textContent = el?.dataset.cursor || "";
      }
    };

    const tick = () => {
      rx += (x - rx) * 0.18;
      ry += (y - ry) * 0.18;
      dot.style.transform = `translate3d(${x}px,${y}px,0)`;
      ring.style.transform = `translate3d(${rx}px,${ry}px,0) scale(${hot ? 2.2 : 1})`;
      raf = requestAnimationFrame(tick);
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("pointermove", onMove);
      dot.remove();
      ring.remove();
    };
  }, []);
  return null;
}
