import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import history from "../../api/__fixtures__/history.json";
import type { HistoryPage as Page } from "../../api/types";
import { jsonResponse, mockFetch, renderAt } from "../../test/render";
import { HistoryPage } from "./HistoryPage";

const PAGE = history as Page;

describe("HistoryPage", () => {
  it("lists stored analyses with links to their details", async () => {
    mockFetch(() => jsonResponse(PAGE));
    renderAt(<HistoryPage />, { path: "/history", pattern: "/history" });

    const table = await screen.findByRole("table");
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(PAGE.items.length);
    const first = PAGE.items[0];
    expect(first).toBeDefined();
    if (first) {
      expect(within(table).getAllByRole("link")[0]).toHaveAttribute("href", `/analyses/${first.id}`);
    }
    expect(screen.getByText(`1–${String(PAGE.items.length)} of ${String(PAGE.total)}`)).toBeInTheDocument();
    if (first) {
      const firstRow = rows[0];
      expect(firstRow).toBeDefined();
      if (firstRow) expect(firstRow).toHaveTextContent(String(Math.round(first.quality_score)));
    }
    // Phone widths get a stacked list with the same items (the table is hidden below the sm breakpoint).
    const list = screen.getByRole("list", { name: "Stored analyses" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(PAGE.items.length);
  });

  it("shows a loading state and then an empty state", async () => {
    mockFetch(() => jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }));
    renderAt(<HistoryPage />, { path: "/history", pattern: "/history" });
    expect(screen.getByRole("status")).toHaveTextContent("Loading history…");
    expect(await screen.findByText("No analyses yet")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("shows an error state when the history cannot be loaded", async () => {
    mockFetch(() =>
      jsonResponse(
        {
          error: {
            code: "DATABASE_UNAVAILABLE",
            message: "The database is unavailable.",
            details: {},
            request_id: "r9",
          },
        },
        503,
      ),
    );
    renderAt(<HistoryPage />, { path: "/history", pattern: "/history" });
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("DATABASE_UNAVAILABLE");
  });

  it("pages through results and resets to the first page when a filter changes", async () => {
    const fetchMock = mockFetch((url) => {
      const offset = Number(new URL(url, "http://x").searchParams.get("offset"));
      return jsonResponse({ ...PAGE, total: 45, offset, limit: 20 });
    });
    const user = userEvent.setup();
    renderAt(<HistoryPage />, { path: "/history", pattern: "/history" });
    await screen.findByRole("table");

    await user.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => {
      expect(fetchMock.mock.calls.at(-1)?.[0]).toContain("offset=20");
    });

    await user.selectOptions(screen.getByLabelText("Detected defect"), "blur");
    await waitFor(() => {
      expect(fetchMock.mock.calls.at(-1)?.[0]).toBe("/api/v1/analyses?limit=20&offset=0&defect=blur");
    });
  });

  it("reads filters, order and page from the URL", async () => {
    const fetchMock = mockFetch(() => jsonResponse({ ...PAGE, total: 45, offset: 20, limit: 20 }));
    renderAt(<HistoryPage />, {
      path: "/history?quality=DEFECTIVE&reliability=limited&sort=created_at&offset=20",
      pattern: "/history",
    });
    await screen.findByRole("table");
    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      "/api/v1/analyses?limit=20&offset=20&sort=created_at&quality_class=DEFECTIVE&reliability=limited",
    );
    expect(screen.getByLabelText("Quality class")).toHaveValue("DEFECTIVE");
    expect(screen.getByLabelText("Order")).toHaveValue("created_at");
    expect(screen.getByText(/page 2 of 3/)).toBeInTheDocument();
  });

  it("ignores invalid URL values instead of sending them", async () => {
    const fetchMock = mockFetch(() => jsonResponse(PAGE));
    renderAt(<HistoryPage />, { path: "/history?quality=GREAT&sort=size&offset=-5", pattern: "/history" });
    await screen.findByRole("table");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/v1/analyses?limit=20&offset=0");
  });

  it("sorts oldest first through the API and clears filters in one step", async () => {
    const fetchMock = mockFetch(() => jsonResponse(PAGE));
    const user = userEvent.setup();
    renderAt(<HistoryPage />, { path: "/history?defect=noise", pattern: "/history" });
    await screen.findByRole("table");

    await user.selectOptions(screen.getByLabelText("Order"), "created_at");
    await waitFor(() => {
      expect(fetchMock.mock.calls.at(-1)?.[0]).toBe(
        "/api/v1/analyses?limit=20&offset=0&sort=created_at&defect=noise",
      );
    });
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    await waitFor(() => {
      expect(fetchMock.mock.calls.at(-1)?.[0]).toBe("/api/v1/analyses?limit=20&offset=0&sort=created_at");
    });
    expect(screen.queryByRole("button", { name: "Clear filters" })).not.toBeInTheDocument();
  });
});
