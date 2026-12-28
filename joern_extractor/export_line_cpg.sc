// Joern Scala script: Collapse raw CPG into Line/Statement-Level CPG (LineVD MSR 2022 standard)
// Extracts 4 relation types between distinct source lines: AST (0), CFG (1), CDG (2), DDG/REACHING_DEF (3)
// Version-proof across Joern 2.x (OverflowDB) and Joern 4.x (FlatGraph).

import java.io.{BufferedWriter, File, FileOutputStream, OutputStreamWriter}
import scala.collection.mutable

def escapeJson(s: String): String = {
  val sb = new StringBuilder(s.length + 8)
  var i = 0
  while (i < s.length) {
    s.charAt(i) match {
      case '"'  => sb.append("\\\"")
      case '\\' => sb.append("\\\\")
      case '\b' => sb.append("\\b")
      case '\f' => sb.append("\\f")
      case '\n' => sb.append("\\n")
      case '\r' => sb.append("\\r")
      case '\t' => sb.append("\\t")
      case c if c < 0x20 => sb.append(f"\\u${c.toInt}%04x")
      case c    => sb.append(c)
    }
    i += 1
  }
  sb.toString()
}

@main def exec(cpgFile: String, outFile: String): Unit = {
  importCpg(cpgFile)

  val byFile = mutable.HashMap.empty[String, mutable.HashSet[(Int, Int, Int)]]
  val linesByFile = mutable.HashMap.empty[String, mutable.HashSet[Int]]

  for (m <- cpg.method.isExternal(false).l) {
    val rawFname = Option(m.filename).getOrElse("")
    if (rawFname.nonEmpty && !rawFname.equals("<empty>") && !rawFname.equals("N/A")) {
      val fname = new File(rawFname).getName
      val edgeSet = byFile.getOrElseUpdate(fname, mutable.HashSet.empty[(Int, Int, Int)])
      val lineSet = linesByFile.getOrElseUpdate(fname, mutable.HashSet.empty[Int])

      val nodes = m.ast.l
      val nodeLine = mutable.HashMap.empty[Long, Int]
      for (n <- nodes) {
        n.lineNumber.foreach { ln =>
          val l = ln.intValue()
          if (l > 0) {
            nodeLine(n.id()) = l
            lineSet += l
          }
        }
      }

      for (u <- nodes) {
        nodeLine.get(u.id()).foreach { srcLine =>
          // 0: AST
          u._astOut.foreach { v =>
            nodeLine.get(v.id()).foreach { dstLine =>
              if (dstLine != srcLine) edgeSet += ((srcLine, 0, dstLine))
            }
          }
          // 1: CFG
          u._cfgOut.foreach { v =>
            nodeLine.get(v.id()).foreach { dstLine =>
              if (dstLine != srcLine) edgeSet += ((srcLine, 1, dstLine))
            }
          }
          // 2: CDG
          u._cdgOut.foreach { v =>
            nodeLine.get(v.id()).foreach { dstLine =>
              if (dstLine != srcLine) edgeSet += ((srcLine, 2, dstLine))
            }
          }
          // 3: DDG (REACHING_DEF)
          u._reachingDefOut.foreach { v =>
            nodeLine.get(v.id()).foreach { dstLine =>
              if (dstLine != srcLine) edgeSet += ((srcLine, 3, dstLine))
            }
          }
        }
      }
    }
  }

  val bw = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(outFile), "UTF-8"))
  try {
    for ((fname, edgeSet) <- byFile) {
      val sortedLines = linesByFile.getOrElse(fname, mutable.HashSet.empty[Int]).toArray.sorted
      val sortedEdges = edgeSet.toArray.sorted
      val sb = new StringBuilder(256)
      sb.append("{\"file\":\"").append(escapeJson(fname)).append("\",\"lines\":[")
      var i = 0
      while (i < sortedLines.length) {
        if (i > 0) sb.append(',')
        sb.append(sortedLines(i))
        i += 1
      }
      sb.append("],\"edges\":[")
      var j = 0
      while (j < sortedEdges.length) {
        if (j > 0) sb.append(',')
        val (s, r, d) = sortedEdges(j)
        sb.append('[').append(s).append(',').append(r).append(',').append(d).append(']')
        j += 1
      }
      sb.append("]}\n")
      bw.write(sb.toString())
    }
  } finally {
    bw.close()
  }
}
