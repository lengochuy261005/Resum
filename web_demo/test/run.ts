import * as fs from "fs";
import * as path from "path";
import { readPdf, readDocx, sectionsFromLines } from "../src/lib/cvparse";
// eslint-disable-next-line @typescript-eslint/no-require-imports
const pdfjs = require("pdfjs-dist/legacy/build/pdf.js");
const JSZip = require("jszip");
const { DOMParser } = require("@xmldom/xmldom");

async function main() {
  const out: Record<string, unknown> = {};
  for (const f of process.argv.slice(2)) {
    const data = new Uint8Array(fs.readFileSync(f));
    let secs;
    if (f.endsWith(".docx")) secs = sectionsFromLines(await readDocx(JSZip, data, (x: string) => new DOMParser().parseFromString(x, "text/xml")), "docx");
    else { const r = await readPdf(pdfjs, data); secs = sectionsFromLines(r.lines, "pdf"); await r.doc.destroy(); }
    out[path.basename(f).replace(/\.(pdf|docx)$/, "")] = secs;
  }
  fs.writeFileSync("test/js_out.json", JSON.stringify(out));
  console.log(Object.keys(out).length, "docs");
}
main();
