import { useEffect, useRef, useState } from "react";

const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

export function Boot({ totalExecutions }: { totalExecutions: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [done, setDone] = useState(false);
  const [count, setCount] = useState(0);

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce || sessionStorage.getItem("jitter-booted")) {
      setDone(true);
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    const start = performance.now();
    const duration = 1400;

    const resize = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      canvas.style.width = `${window.innerWidth}px`;
      canvas.style.height = `${window.innerHeight}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener("resize", resize);

    const draw = (now: number) => {
      const t = Math.min(1, (now - start) / duration);
      const ease = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      const cell = Math.max(10, Math.floor(window.innerWidth / 64));
      const cols = Math.ceil(window.innerWidth / cell);
      const rows = Math.ceil(window.innerHeight / cell);
      ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
      ctx.fillStyle = "#0c0c0b";
      ctx.fillRect(0, 0, window.innerWidth, window.innerHeight);
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const threshold = (BAYER[(r & 3) * 4 + (c & 3)] + 0.5) / 16;
          if (ease < threshold) {
            ctx.fillStyle = (r + c) % 7 === 0 ? "#ff5a1f" : "#ece7da";
            ctx.fillRect(c * cell, r * cell, cell + 1, cell + 1);
          }
        }
      }
      setCount(Math.round(ease * totalExecutions));
      if (t < 1) raf = requestAnimationFrame(draw);
      else {
        sessionStorage.setItem("jitter-booted", "1");
        setDone(true);
      }
    };
    raf = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
    };
  }, [totalExecutions]);

  if (done) return null;
  return (
    <div className="boot" aria-hidden>
      <canvas ref={canvasRef} />
      <div className="mono">{count.toLocaleString()} executions</div>
    </div>
  );
}
