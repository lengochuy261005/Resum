// DOCX -> paged layout in the browser (docx-preview), then word boxes measured from the DOM,
// so a DOCX goes through the same line / column / bbox pipeline as a PDF.
import { renderAsync } from "docx-preview";
import { linesFromWords, type Box, type Line, type PdfPageInfo } from "./cvparse";

const PT = 0.75; // CSS px -> PDF points

export async function layoutDocx(data: Uint8Array, host: HTMLElement, styleHost: HTMLElement):
    Promise<{ lines: Line[]; pages: PdfPageInfo[]; pageEls: HTMLElement[] }> {
  host.replaceChildren(); styleHost.replaceChildren();
  await renderAsync(data, host, styleHost, { inWrapper: false, ignoreLastRenderedPageBreak: false, ignoreWidth: false, ignoreHeight: false });
  await document.fonts?.ready;
  const pageEls = [...host.querySelectorAll<HTMLElement>("section.docx")];
  const lines: Line[] = [], pages: PdfPageInfo[] = [];
  pageEls.forEach((el, page) => {
    const pr = el.getBoundingClientRect();
    const items: { text: string; box: Box; size: number; bold: boolean }[] = [];
    const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let n = walk.nextNode() as Text | null; n; n = walk.nextNode() as Text | null) {
      const cs = getComputedStyle(n.parentElement!);
      if (cs.display === "none" || cs.visibility === "hidden") continue;
      const size = parseFloat(cs.fontSize) * PT, bold = Number(cs.fontWeight) >= 600;
      for (const m of n.data.matchAll(/\S+/g)) {
        range.setStart(n, m.index!); range.setEnd(n, m.index! + m[0].length);
        const r = range.getClientRects()[0];
        if (!r || !r.width) continue;
        items.push({ text: m[0], size, bold,
          box: [(r.left - pr.left) * PT, (r.top - pr.top) * PT, (r.right - pr.left) * PT, (r.bottom - pr.top) * PT] });
      }
    }
    pages.push({ width: pr.width * PT, height: pr.height * PT, hasText: items.length > 0 });
    lines.push(...linesFromWords(items, page, pr.width * PT));
  });
  return { lines, pages, pageEls };
}
