import { useEffect, useState } from "react";
import { Link, Route, Routes, useLocation } from "react-router-dom";
import { Boot } from "./components/Boot";
import { Cursor } from "./components/Cursor";
import { IndexData, loadIndex } from "./shared/data";
import { DashboardPage } from "./pages/DashboardPage";
import { LandingPage } from "./pages/LandingPage";

export default function App() {
  const [index, setIndex] = useState<IndexData | null>(null);
  const [missing, setMissing] = useState(false);
  const loc = useLocation();

  useEffect(() => {
    loadIndex().then((d) => {
      if (!d) setMissing(true);
      else setIndex(d);
    });
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [loc.pathname]);

  return (
    <>
      <div className="site-grid" aria-hidden />
      <div className="site-grain" aria-hidden />
      <Cursor />
      {index && <Boot totalExecutions={index.totals.test_executions || 0} />}
      <div className="shell">
        <nav className="nav">
          <Link to="/" className="nav-brand" data-cursor="HOME">Jitter</Link>
          <div className="nav-links">
            <a href="/#method" data-cursor="JUMP">Method</a>
            <a href="/#results" data-cursor="JUMP">Field</a>
            <Link to={index?.projects[0] ? `/scan/${index.projects[0].name}` : "/"} data-cursor="OPEN">
              Dashboard
            </Link>
            <a href="https://github.com/AaravPilania/Jitter" data-cursor="REPO" target="_blank" rel="noreferrer">
              GitHub
            </a>
          </div>
        </nav>
      </div>
      {missing ? (
        <div className="shell missing mono">
          No scan data found. Run <code>python scripts/export_frontend_data.py</code> after
          <code> scripts/run_idoft_e2e.py</code>.
        </div>
      ) : (
        <Routes>
          <Route path="/" element={<LandingPage index={index} />} />
          <Route path="/scan/:name" element={<DashboardPage index={index} />} />
        </Routes>
      )}
    </>
  );
}
