import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ApiError } from "../api/client";
import { ErrorNotice } from "../components/ui/States";
import { limitText } from "./limits";

describe("limitText", () => {
  it("names each limit the server reports", () => {
    expect(limitText({ min_side: 64 })).toBe("Both sides must be at least 64 px.");
    expect(limitText({ max_pixels: 50_000_000 })).toBe(
      "The image can have at most 50 megapixels (50,000,000 pixels).",
    );
    expect(limitText({ max_pixels: 2_500_000 })).toBe(
      "The image can have at most 2.5 megapixels (2,500,000 pixels).",
    );
    expect(limitText({ max_upload_bytes: 15 * 1024 * 1024 })).toBe("The largest accepted file is 15.00 MiB.");
    expect(limitText({ max_aspect_ratio: 20 })).toBe(
      "The longer side can be at most 20 times the shorter side.",
    );
    expect(limitText({ allowed_formats: ["jpeg", "png"] })).toBe("Accepted formats: JPEG, PNG.");
    expect(limitText({ max_batch_files: 10, received: 11 })).toBe("A batch can contain at most 10 files.");
    expect(limitText({ max_batch_bytes: 50 * 1024 * 1024 })).toBe(
      "A batch can be at most 50.00 MiB in total.",
    );
  });

  it("ignores details that carry no usable limit", () => {
    expect(limitText(undefined)).toBeNull();
    expect(limitText({})).toBeNull();
    expect(limitText({ waited_seconds: 30 })).toBeNull();
    expect(limitText({ min_side: "64", max_pixels: -1, allowed_formats: [1, 2] })).toBeNull();
  });
});

describe("ErrorNotice", () => {
  it("shows the server's limit next to its message", () => {
    const error = new ApiError(
      "The image is smaller than the minimum supported size.",
      "IMAGE_TOO_SMALL",
      422,
      "r1",
      { min_side: 64 },
    );
    render(<ErrorNotice error={error} />);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The image is smaller than the minimum supported size.");
    expect(alert).toHaveTextContent("Both sides must be at least 64 px.");
    expect(alert).toHaveTextContent("IMAGE_TOO_SMALL");
  });

  it("adds nothing when the error has no limit", () => {
    render(<ErrorNotice error={new ApiError("Busy.", "SERVICE_BUSY", 503, null, { max_concurrent: 2 })} />);
    expect(screen.getByRole("alert").querySelectorAll("p")).toHaveLength(3);
  });
});
