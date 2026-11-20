// Shared look of the thesis report chapters (the faculty's template): A4,
// Times New Roman 13, 1.5 line spacing, justified body, numbered headings typed
// in the text, a footer with the students' names and the page number.
const {
  Document, Paragraph, TextRun, AlignmentType, LevelFormat, Footer, PageNumber,
  HeadingLevel, Table, TableRow, TableCell, WidthType, BorderStyle, ShadingType,
} = require("docx");

const FONT = "Times New Roman";
const SIZE = 26; // 13 pt
const LINE = 360; // 1.5 lines
const AUTHORS = "[Họ tên sinh viên 1] – [Họ tên sinh viên 2]";

const run = (text, o = {}) => new TextRun({ text, font: FONT, size: SIZE, ...o });

// A body paragraph; `parts` is a string or a list of strings / [text, {bold|italics}]
function p(parts, o = {}) {
  const list = Array.isArray(parts) ? parts : [parts];
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 120, line: LINE },
    ...o,
    children: list.map((x) => (Array.isArray(x) ? run(x[0], x[1]) : run(x))),
  });
}

const bullet = (parts) =>
  p(parts, { numbering: { reference: "dots", level: 0 }, spacing: { after: 60, line: LINE } });

const chapter = (num, title) =>
  new Paragraph({
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 360 },
    pageBreakBefore: true,
    // "CHƯƠNG n" on one line, the title under it (a long title never leaves a lone word)
    children: [run(`CHƯƠNG ${num}`, { bold: true, size: 28 }), run(title, { bold: true, size: 28, break: 1 })],
  });

const h2 = (text) =>
  new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 120, line: LINE }, keepNext: true,
    children: [run(text, { bold: true })] });

const h3 = (text) =>
  new Paragraph({ heading: HeadingLevel.HEADING_3, spacing: { before: 180, after: 100, line: LINE }, keepNext: true,
    children: [run(text, { bold: true, italics: true })] });

// a table's caption sits above it and must stay on the same page as the table; the caption
// styles (BangCaption / HinhCaption) feed the lists of tables and figures in the full report
const caption = (text) =>
  new Paragraph({ style: text.startsWith("Bảng") ? "BangCaption" : "HinhCaption",
    alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 }, keepNext: text.startsWith("Bảng"),
    children: [run(text, { italics: true, bold: true, size: 24 })] });

// A simple table: header row bold and shaded; widths in DXA summing to `total`
function table(header, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const cell = (text, w, head) =>
    new TableCell({
      width: { size: w, type: WidthType.DXA },
      borders,
      shading: head ? { type: ShadingType.CLEAR, fill: "E7E6E6", color: "auto" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      // "\n" in a cell starts a new line (a paragraph of its own)
      children: String(text).split("\n").map((line) => new Paragraph({
        alignment: head ? AlignmentType.CENTER : AlignmentType.LEFT, spacing: { after: 0, line: 300 },
        children: [run(line, { bold: !!head, size: 24 })] })),
    });
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false)) })),
    ],
  });
}

const PAGE = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } };

function footer(numbered = true) {
  return new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
    children: numbered ? [run(AUTHORS + "    ", { size: 22 }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 22 })] : [] })] });
}

function makeDoc(children) {
  return makeReport([{ children }]);
}

// Several sections: [{children, numbering: "roman" | "decimal" | "none", start}]
function makeReport(parts) {
  const { NumberFormat } = require("docx");
  return new Document({
    creator: "KLTN",
    features: { updateFields: true }, // Word fills the table of contents and the lists when the file opens
    styles: {
      default: { document: { run: { font: FONT, size: SIZE } } },
      paragraphStyles: [
        { id: "HinhCaption", name: "HinhCaption", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { alignment: AlignmentType.CENTER } },
        { id: "BangCaption", name: "BangCaption", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { alignment: AlignmentType.CENTER } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 0, after: 360 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: SIZE, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
        { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: SIZE, bold: true, italics: true }, paragraph: { spacing: { before: 180, after: 100 }, keepNext: true, outlineLevel: 2 } },
      ],
    },
    numbering: {
      config: [{ reference: "dots", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }],
    },
    // A4; top / bottom 2 cm, left 3 cm, right 2 cm
    sections: parts.map((s) => ({
      properties: {
        page: s.numbering && s.numbering !== "none"
          ? { ...PAGE, pageNumbers: { start: s.start || 1,
              formatType: s.numbering === "roman" ? NumberFormat.LOWER_ROMAN : NumberFormat.DECIMAL } }
          : PAGE,
      },
      footers: { default: footer(s.numbering !== "none") },
      children: s.children,
    })),
  });
}

// A picture centred on the page, its caption under it ("Hình x.y ...")
function figure(file, captionText, widthPx = 560) {
  const fs = require("fs");
  const { ImageRun } = require("docx");
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG header
  const width = Math.min(widthPx, 600);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf, transformation: { width, height: Math.round((width * h) / w) } })] }),
    caption(captionText),
  ];
}

// A formula centred, its number "(x.y)" at the right margin; `parts` as in p()
function equation(parts, num) {
  const { TabStopType } = require("docx");
  const list = Array.isArray(parts) ? parts : [parts];
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: 4535 }, { type: TabStopType.RIGHT, position: 9071 }],
    spacing: { before: 60, after: 120, line: LINE },
    children: [run("\t"), ...list.map((x) => (Array.isArray(x) ? run(x[0], x[1]) : run(x, { italics: true }))), run(`\t(${num})`)],
  });
}

module.exports = { p, bullet, chapter, h2, h3, caption, table, figure, equation, makeDoc, makeReport, run, FONT, SIZE, LINE };
