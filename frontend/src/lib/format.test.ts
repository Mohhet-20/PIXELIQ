import { describe, expect, it } from "vitest";

import { bytes, percent } from "./format";

describe("percent", () => {
  it("formats ordinary probabilities", () => {
    expect(percent(0.2921)).toBe("29.2%");
    expect(percent(0)).toBe("0.0%");
    expect(percent(1)).toBe("100.0%");
  });

  it("never shows a non-zero probability as an exact 0% or 100%", () => {
    expect(percent(0.0003)).toBe("<0.1%");
    expect(percent(0.99996)).toBe(">99.9%");
    expect(percent(0.0005)).toBe("0.1%");
  });
});

describe("bytes", () => {
  it("uses binary units", () => {
    expect(bytes(15 * 1024 * 1024)).toBe("15.00 MiB");
  });
});
