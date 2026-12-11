import * as fs from "fs";
import { readPdf, findHeadings } from "../src/lib/cvparse";
const pdfjs = require("pdfjs-dist/legacy/build/pdf.js");
(async () => {
  const r = await readPdf(pdfjs, new Uint8Array(fs.readFileSync(process.argv[2])));
  const h = findHeadings(r.lines);
  r.lines.slice(0, 30).forEach((l, i) => console.log(i, h.get(i) || "", l.size.toFixed(1), +l.bold, l.column, l.bbox.map(v => Math.round(v)).join(","), l.text.slice(0, 50)));
})();
