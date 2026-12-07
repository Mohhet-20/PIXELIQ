import { type QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Link, NavLink, Outlet, Route, Routes } from "react-router";

import { EmptyState } from "../components/ui/States";
import { useDocumentTitle } from "../lib/useDocumentTitle";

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
      <header className="sticky top-0 z-10 border-b border-line bg-surface/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3 sm:px-6">
          <NavLink to="/" className="flex items-center gap-2.5" aria-label="PIXELIQ home">
            <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
              <rect x="1" y="1" width="9" height="9" rx="2" className="fill-accent" />
              <rect x="12" y="1" width="9" height="9" rx="2" className="fill-accent/45" />
              <rect x="1" y="12" width="9" height="9" rx="2" className="fill-accent/45" />
              <rect x="12" y="12" width="9" height="9" rx="2" className="fill-ink" />
            </svg>
            <span className="text-base font-semibold tracking-tight text-ink">PIXELIQ</span>
            <span className="hidden border-l border-line pl-2.5 text-sm text-muted md:inline">
              Image quality analysis
            </span>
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
      <footer className="mx-auto max-w-7xl border-t border-line px-4 py-6 text-xs leading-5 text-muted sm:px-6">
        <p>
          Results come from models trained on synthetic degradations; real-world accuracy has not been
          established.
        </p>
        <p className="mt-1">
          Analysis runs on this server with a frozen model. No image is sent to an external service.
        </p>
        <p className="mt-3">PIXELIQ · developed and maintained by Balaka Mohhet</p>
      </footer>
    </div>
  );
}

function NotFound() {
  useDocumentTitle("Page not found");
  return (
    <EmptyState title="This page does not exist">
      <Link to="/" className="font-medium text-accent hover:underline">
        Analyse an image
      </Link>
    </EmptyState>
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
        <Route path="*" element={<NotFound />} />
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
