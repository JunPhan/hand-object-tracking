// The whole report in one Word file: covers, front matter (i, ii…), chapters 1-5 and back matter (1, 2…)
// node full.js <out.docx> <figures dir> <charts dir>
const fs = require("fs");
const path = require("path");
const { Packer } = require("docx");
const { makeReport } = require("./report_lib");
const { covers, front } = require("./front");
const { references, appendices, worklog } = require("./back");

const [OUT, FIG, CHARTS] = process.argv.slice(2);
const body = [
  ...require("./ch1")(FIG, CHARTS),
  ...require("./ch2")(FIG, CHARTS),
  ...require("./ch3")(FIG, CHARTS),
  ...require("./ch4")(FIG, CHARTS),
  ...require("./ch5")(),
  ...references(),
  ...appendices(),
  ...worklog(),
];
const doc = makeReport([
  { children: covers(), numbering: "none" },
  { children: front(), numbering: "roman", start: 1 },
  { children: body, numbering: "decimal", start: 1 },
]);
Packer.toBuffer(doc).then((buf) => {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, buf);
  console.log("wrote", OUT);
});
