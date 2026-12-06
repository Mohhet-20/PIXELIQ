import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { imageFile, stubObjectUrls } from "../../test/render";
import { UploadPanel } from "./UploadPanel";

function fileInput(): HTMLInputElement {
  return screen.getByLabelText(/drop an image here/i);
}

describe("UploadPanel", () => {
  it("previews a chosen image and submits it", async () => {
    stubObjectUrls();
    const onAnalyze = vi.fn();
    const user = userEvent.setup();
    render(<UploadPanel onAnalyze={onAnalyze} busy={false} />);

    const file = imageFile("scene.png");
    await user.upload(fileInput(), file);

    expect(screen.getByRole("img", { name: "Preview of scene.png" })).toHaveAttribute("src", "blob:preview");
    expect(screen.getByText(/the image is not stored/i)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Analyse image" }));
    expect(onAnalyze).toHaveBeenCalledWith(file);
  });

  it("shows a validation message and no submit button for an unsupported file", async () => {
    stubObjectUrls();
    const onAnalyze = vi.fn();
    const user = userEvent.setup({ applyAccept: false });
    render(<UploadPanel onAnalyze={onAnalyze} busy={false} />);

    await user.upload(fileInput(), imageFile("notes.txt", "text/plain"));

    expect(screen.getByRole("alert")).toHaveTextContent(/JPEG, PNG, WebP or BMP/);
    expect(fileInput()).toHaveAttribute("aria-describedby");
    expect(screen.queryByRole("button", { name: "Analyse image" })).not.toBeInTheDocument();
  });

  it("accepts a dropped file and revokes the previous preview", () => {
    const { create, revoke } = stubObjectUrls();
    render(<UploadPanel onAnalyze={vi.fn()} busy={false} />);
    const zone = screen.getByTestId("dropzone");

    fireEvent.drop(zone, { dataTransfer: { files: [imageFile("first.png")] } });
    fireEvent.drop(zone, { dataTransfer: { files: [imageFile("second.jpg", "image/jpeg")] } });

    expect(create).toHaveBeenCalledTimes(2);
    expect(revoke).toHaveBeenCalledWith("blob:preview");
    expect(screen.getByRole("img", { name: "Preview of second.jpg" })).toBeInTheDocument();
  });

  it("disables input and the button while an analysis is running", async () => {
    stubObjectUrls();
    const user = userEvent.setup();
    const { rerender } = render(<UploadPanel onAnalyze={vi.fn()} busy={false} />);
    await user.upload(fileInput(), imageFile());
    rerender(<UploadPanel onAnalyze={vi.fn()} busy />);

    expect(fileInput()).toBeDisabled();
    expect(screen.getByRole("button", { name: "Analysing…" })).toBeDisabled();
  });
});
