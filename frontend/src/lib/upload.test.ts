import { describe, expect, it } from "vitest";

import { imageFile } from "../test/render";
import { checkFile } from "./upload";

describe("checkFile", () => {
  it("accepts supported images by MIME type or extension", () => {
    expect(checkFile(imageFile("a.png", "image/png"))).toBeNull();
    expect(checkFile(imageFile("a.JPG", ""))).toBeNull();
    expect(checkFile(imageFile("a.webp", "image/webp"))).toBeNull();
  });

  it("rejects other file types", () => {
    expect(checkFile(imageFile("notes.txt", "text/plain"))).toMatch(/JPEG, PNG, WebP or BMP/);
    expect(checkFile(imageFile("anim.gif", "image/gif"))).toMatch(/JPEG, PNG, WebP or BMP/);
  });

  it("rejects empty and oversized files", () => {
    expect(checkFile(imageFile("a.png", "image/png", 0))).toBe("The file is empty.");
    expect(checkFile(imageFile("a.png", "image/png", 2048), 1024)).toMatch(/the limit is/);
  });
});
