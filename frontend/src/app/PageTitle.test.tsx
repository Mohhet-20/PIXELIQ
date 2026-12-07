import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { PageHeader } from "../components/ui/PageHeader";
import { jsonResponse, mockFetch } from "../test/render";
import { AppRoutes } from "./App";

describe("page titles", () => {
  it("names the browser tab after the page heading", () => {
    const { rerender } = render(<PageHeader title="History" />);
    expect(screen.getByRole("heading", { level: 1, name: "History" })).toBeInTheDocument();
    expect(document.title).toBe("History · PIXELIQ");
    rerender(<PageHeader title="Model" />);
    expect(document.title).toBe("Model · PIXELIQ");
  });

  it("titles the not-found page", () => {
    mockFetch(() => jsonResponse({}));
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={["/no-such-page"]}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    expect(screen.getByText("This page does not exist")).toBeInTheDocument();
    expect(document.title).toBe("Page not found · PIXELIQ");
  });
});
