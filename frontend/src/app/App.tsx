import { type QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, NavLink, Outlet, Route, Routes } from "react-router";

import { AnalysisDetailPage } from "../features/analysis/AnalysisDetailPage";
import { AnalyzePage } from "../features/analysis/AnalyzePage";
import { BatchPage } from "../features/batch/BatchPage";
import { HistoryPage } from "../features/history/HistoryPage";
import { ModelPage } from "../features/model/ModelPage";
import { createQueryClient } from "./queryClient";

const NAV = [
  { to: "/", label: "Analyse", end: true },
  { to: "/batch", label: "Batch", end: false },
  { to: "/history", label: "History", end: false },
  { to: "/model", label: "Model", end: false },
];

export function Layout() {
  return (
    <div className="min-h-screen">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:rounded focus:bg-surface focus:px-3 focus:py-2"
      >
        Skip to content
      </a>
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <NavLink to="/" className="flex items-center gap-2" aria-label="PIXELIQ home">
            <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
              <rect x="1" y="1" width="9" height="9" rx="2" className="fill-accent" />
              <rect x="12" y="1" width="9" height="9" rx="2" className="fill-accent/45" />
              <rect x="1" y="12" width="9" height="9" rx="2" className="fill-accent/45" />
              <rect x="12" y="12" width="9" height="9" rx="2" className="fill-ink" />
            </svg>
            <span className="text-base font-semibold tracking-tight text-ink">PIXELIQ</span>
          </NavLink>
          <nav aria-label="Main">
            <ul className="flex gap-1">
              {NAV.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) =>
                      `rounded-lg px-3 py-1.5 text-sm font-medium ${
                        isActive ? "bg-accent-soft text-accent" : "text-muted hover:text-ink"
                      }`
                    }
                  >
                    {item.label}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>
      <main id="main" className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
        <Outlet />
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-8 text-xs text-muted sm:px-6">
        Results come from models trained on synthetic degradations; real-world accuracy has not been
        established.
      </footer>
    </div>
  );
}

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<AnalyzePage />} />
        <Route path="batch" element={<BatchPage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="analyses/:id" element={<AnalysisDetailPage />} />
        <Route path="model" element={<ModelPage />} />
        <Route path="*" element={<p className="text-sm text-muted">This page does not exist.</p>} />
      </Route>
    </Routes>
  );
}

export function App({ queryClient = createQueryClient() }: { queryClient?: QueryClient }) {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
