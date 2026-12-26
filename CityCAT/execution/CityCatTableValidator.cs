// Streaming validator for CityCAT result tables (RSL and max-depth CSV).
//
// Loaded by run_citycat_batch.ps1 through Add-Type. It must compile as C# 5
// under Windows PowerShell 5.1 (.NET Framework 4.x CodeDom): no string
// interpolation, no expression-bodied members, no '?.', no 'out var', no
// auto-property initialisers.
//
// One pass over the file with a 4 MiB buffer; memory is bounded by the
// buffer, the longest line and the caller's cell bit array (one bit per DEM
// cell), never by the number of rows.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;

namespace CityCatRunner
{
    /// <summary>DEM grid from the ESRI ASCII header, used to map coordinates to cells.</summary>
    public sealed class GridSpec
    {
        public int NCols;
        public int NRows;
        /// <summary>Lower-left corner of the grid (not the centre of the lower-left cell).</summary>
        public double XllCorner;
        public double YllCorner;
        public double CellSize;
        /// <summary>Maximum distance (m) of a coordinate from its DEM cell centre.</summary>
        public double CentreTolerance;

        public long CellCount { get { return (long)NCols * (long)NRows; } }

        public byte[] NewBitArray()
        {
            return new byte[(int)((CellCount + 7) / 8)];
        }
    }

    /// <summary>Result of validating one file. Line numbers are 1-based (line 1 is the header); 0 means none.</summary>
    public sealed class TableCheck
    {
        public string Path = "";
        public string Header = "";
        public long Bytes;
        public double Seconds;
        public long DataRows;
        public long BlankLines;
        public long MalformedRows;
        public long NonfiniteRows;
        public long NegativeDepthRows;
        public long OutsideExtentRows;
        public long OffGridRows;
        public long DuplicateRows;
        public long FirstMalformedLine;
        public long FirstNonfiniteLine;
        public long FirstNegativeDepthLine;
        public long FirstOutsideExtentLine;
        public long FirstOffGridLine;
        public long FirstDuplicateLine;
        public string FirstMalformedText = "";
        public double MinDepth = double.NaN;
        /// <summary>SHA-256 of the ordered coordinate stream (DEM cell index per row, or the raw x/y doubles without a grid).</summary>
        public string CoordinateSha256 = "";
        public bool GridChecked;
        public string Error = "";

        public long FirstProblemLine
        {
            get
            {
                long best = 0;
                long[] all = new long[] { FirstMalformedLine, FirstNonfiniteLine, FirstNegativeDepthLine, FirstOutsideExtentLine, FirstOffGridLine, FirstDuplicateLine };
                for (int i = 0; i < all.Length; i++) { if (all[i] > 0 && (best == 0 || all[i] < best)) { best = all[i]; } }
                return best;
            }
        }

        public double MegabytesPerSecond
        {
            get { return Seconds > 0 ? Bytes / 1048576.0 / Seconds : 0.0; }
        }
    }

    public static class TableValidator
    {
        private const int BufferSize = 4 * 1024 * 1024;
        private static readonly double[] Pow10 = BuildPow10();

        private static double[] BuildPow10()
        {
            double[] p = new double[23];
            p[0] = 1.0;
            for (int i = 1; i < p.Length; i++) { p[i] = p[i - 1] * 10.0; }
            return p;
        }

        // Token classes
        private const int TokOk = 0;
        private const int TokNonfinite = 1;
        private const int TokMalformed = 2;

        /// <summary>
        /// Validates every data row of an RSL file (5 whitespace-separated
        /// fields: XCen YCen Depth Vx Vy) or a max-depth CSV file (3
        /// comma-separated fields: XCen,YCen,Depth). grid may be null (no
        /// extent, cell-centre or duplicate checks). bits must be
        /// grid.NewBitArray() when grid is given; it is cleared and, on return,
        /// holds the set of cells present in this file.
        /// </summary>
        public static TableCheck Validate(string path, bool maxDepth, GridSpec grid, double negativeDepthTolerance, byte[] bits)
        {
            TableCheck r = new TableCheck();
            r.Path = path;
            r.GridChecked = grid != null;
            if (grid != null)
            {
                if (bits == null || bits.LongLength * 8 < grid.CellCount) { throw new ArgumentException("bit array smaller than the grid"); }
                Array.Clear(bits, 0, bits.Length);
            }
            Stopwatch sw = Stopwatch.StartNew();
            SHA256 sha = SHA256.Create();
            byte[] hashBuf = new byte[64 * 1024];
            int hashFill = 0;
            byte[] buf = new byte[BufferSize];
            byte[] line = new byte[256];
            int lineLen = 0;
            long lineNo = 0;
            double[] vals = new double[5];
            int[] cls = new int[5];
            int nFields = maxDepth ? 3 : 5;
            try
            {
                using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 4096, FileOptions.SequentialScan))
                {
                    r.Bytes = fs.Length;
                    int n;
                    while ((n = fs.Read(buf, 0, buf.Length)) > 0)
                    {
                        int start = 0;
                        for (int i = 0; i < n; i++)
                        {
                            if (buf[i] != (byte)'\n') { continue; }
                            int segLen = i - start;
                            if (lineLen == 0)
                            {
                                lineNo++;
                                ProcessLine(buf, start, segLen, lineNo, r, maxDepth, nFields, grid, negativeDepthTolerance, bits, vals, cls, sha, hashBuf, ref hashFill);
                            }
                            else
                            {
                                Append(ref line, ref lineLen, buf, start, segLen);
                                lineNo++;
                                ProcessLine(line, 0, lineLen, lineNo, r, maxDepth, nFields, grid, negativeDepthTolerance, bits, vals, cls, sha, hashBuf, ref hashFill);
                                lineLen = 0;
                            }
                            start = i + 1;
                        }
                        if (start < n) { Append(ref line, ref lineLen, buf, start, n - start); }
                    }
                    if (lineLen > 0)
                    {
                        lineNo++;
                        ProcessLine(line, 0, lineLen, lineNo, r, maxDepth, nFields, grid, negativeDepthTolerance, bits, vals, cls, sha, hashBuf, ref hashFill);
                    }
                }
                if (hashFill > 0) { sha.TransformBlock(hashBuf, 0, hashFill, null, 0); }
                sha.TransformFinalBlock(new byte[0], 0, 0);
                r.CoordinateSha256 = ToHex(sha.Hash);
            }
            catch (Exception ex)
            {
                r.Error = ex.GetType().Name + ": " + ex.Message;
            }
            finally
            {
                sha.Dispose();
                sw.Stop();
                r.Seconds = sw.Elapsed.TotalSeconds;
            }
            return r;
        }

        /// <summary>True when both bit arrays mark exactly the same cells.</summary>
        public static bool SameCells(byte[] a, byte[] b)
        {
            if (a == null || b == null || a.Length != b.Length) { return false; }
            for (int i = 0; i < a.Length; i++) { if (a[i] != b[i]) { return false; } }
            return true;
        }

        /// <summary>Number of cells marked in a but not in b.</summary>
        public static long CellsNotIn(byte[] a, byte[] b)
        {
            long c = 0;
            for (int i = 0; i < a.Length; i++)
            {
                int d = a[i] & ~b[i];
                while (d != 0) { c += d & 1; d >>= 1; }
            }
            return c;
        }

        private static void Append(ref byte[] line, ref int lineLen, byte[] src, int start, int len)
        {
            if (lineLen + len > line.Length)
            {
                int size = line.Length;
                while (size < lineLen + len) { size *= 2; }
                byte[] grown = new byte[size];
                Buffer.BlockCopy(line, 0, grown, 0, lineLen);
                line = grown;
            }
            Buffer.BlockCopy(src, start, line, lineLen, len);
            lineLen += len;
        }

        private static void ProcessLine(byte[] b, int s, int len, long lineNo, TableCheck r, bool maxDepth, int nFields,
                                        GridSpec grid, double negTol, byte[] bits, double[] vals, int[] cls,
                                        SHA256 sha, byte[] hashBuf, ref int hashFill)
        {
            int e = s + len;
            if (e > s && b[e - 1] == (byte)'\r') { e--; }
            if (lineNo == 1)
            {
                r.Header = System.Text.Encoding.ASCII.GetString(b, s, Math.Min(e - s, 4096));
                return;
            }
            // blank line (only spaces/tabs): skipped, counted
            int p = s;
            while (p < e && (b[p] == (byte)' ' || b[p] == (byte)'\t')) { p++; }
            if (p == e) { r.BlankLines++; return; }

            r.DataRows++;
            int nTok = 0;
            bool malformed = false;
            if (maxDepth)
            {
                int tokStart = s;
                for (int i = s; i <= e; i++)
                {
                    if (i == e || b[i] == (byte)',')
                    {
                        int a = tokStart, z = i;
                        while (a < z && (b[a] == (byte)' ' || b[a] == (byte)'\t')) { a++; }
                        while (z > a && (b[z - 1] == (byte)' ' || b[z - 1] == (byte)'\t')) { z--; }
                        if (nTok >= nFields || a == z) { malformed = true; break; }
                        cls[nTok] = ParseToken(b, a, z, out vals[nTok]);
                        nTok++;
                        tokStart = i + 1;
                    }
                }
            }
            else
            {
                int i = s;
                while (true)
                {
                    while (i < e && (b[i] == (byte)' ' || b[i] == (byte)'\t')) { i++; }
                    if (i >= e) { break; }
                    int a = i;
                    while (i < e && b[i] != (byte)' ' && b[i] != (byte)'\t') { i++; }
                    if (nTok >= nFields) { malformed = true; break; }
                    cls[nTok] = ParseToken(b, a, i, out vals[nTok]);
                    nTok++;
                }
            }
            if (!malformed && nTok != nFields) { malformed = true; }
            if (!malformed)
            {
                for (int k = 0; k < nFields; k++) { if (cls[k] == TokMalformed) { malformed = true; break; } }
            }
            if (malformed)
            {
                r.MalformedRows++;
                if (r.FirstMalformedLine == 0)
                {
                    r.FirstMalformedLine = lineNo;
                    r.FirstMalformedText = System.Text.Encoding.ASCII.GetString(b, s, Math.Min(e - s, 120));
                }
                AppendHash(sha, hashBuf, ref hashFill, -1L);
                return;
            }
            bool nonfinite = false;
            for (int k = 0; k < nFields; k++) { if (cls[k] == TokNonfinite) { nonfinite = true; break; } }
            if (nonfinite)
            {
                r.NonfiniteRows++;
                if (r.FirstNonfiniteLine == 0) { r.FirstNonfiniteLine = lineNo; }
            }
            if (cls[2] == TokOk)
            {
                double d = vals[2];
                if (double.IsNaN(r.MinDepth) || d < r.MinDepth) { r.MinDepth = d; }
                if (d < -negTol)
                {
                    r.NegativeDepthRows++;
                    if (r.FirstNegativeDepthLine == 0) { r.FirstNegativeDepthLine = lineNo; }
                }
            }
            if (cls[0] != TokOk || cls[1] != TokOk)
            {
                AppendHash(sha, hashBuf, ref hashFill, -2L);
                return;
            }
            double x = vals[0], y = vals[1];
            if (grid == null)
            {
                AppendHash(sha, hashBuf, ref hashFill, BitConverter.DoubleToInt64Bits(x + 0.0));
                AppendHash(sha, hashBuf, ref hashFill, BitConverter.DoubleToInt64Bits(y + 0.0));
                return;
            }
            double fc = (x - grid.XllCorner) / grid.CellSize - 0.5;
            double fr = (y - grid.YllCorner) / grid.CellSize - 0.5;
            double rc = Math.Round(fc), rr = Math.Round(fr);
            if (rc < 0 || rc >= grid.NCols || rr < 0 || rr >= grid.NRows)
            {
                r.OutsideExtentRows++;
                if (r.FirstOutsideExtentLine == 0) { r.FirstOutsideExtentLine = lineNo; }
                AppendHash(sha, hashBuf, ref hashFill, -3L);
                return;
            }
            if (Math.Abs(fc - rc) * grid.CellSize > grid.CentreTolerance || Math.Abs(fr - rr) * grid.CellSize > grid.CentreTolerance)
            {
                r.OffGridRows++;
                if (r.FirstOffGridLine == 0) { r.FirstOffGridLine = lineNo; }
                AppendHash(sha, hashBuf, ref hashFill, -4L);
                return;
            }
            long cell = (long)rr * grid.NCols + (long)rc;
            int byteIx = (int)(cell >> 3);
            byte mask = (byte)(1 << (int)(cell & 7));
            if ((bits[byteIx] & mask) != 0)
            {
                r.DuplicateRows++;
                if (r.FirstDuplicateLine == 0) { r.FirstDuplicateLine = lineNo; }
            }
            else
            {
                bits[byteIx] = (byte)(bits[byteIx] | mask);
            }
            AppendHash(sha, hashBuf, ref hashFill, cell);
        }

        private static void AppendHash(SHA256 sha, byte[] hashBuf, ref int hashFill, long v)
        {
            if (hashFill + 8 > hashBuf.Length)
            {
                sha.TransformBlock(hashBuf, 0, hashFill, null, 0);
                hashFill = 0;
            }
            for (int i = 0; i < 8; i++) { hashBuf[hashFill + i] = (byte)(v >> (8 * i)); }
            hashFill += 8;
        }

        /// <summary>
        /// Strict decimal syntax [+-]?(digits[.digits*] | .digits)([eE][+-]?digits)?,
        /// as the Python comparator. Windows CRT / .NET spellings of NaN and
        /// infinity are non-finite, case-insensitively; so is overflow (1e400).
        /// Anything else is malformed.
        /// </summary>
        private static int ParseToken(byte[] b, int s, int e, out double value)
        {
            value = 0.0;
            int i = s;
            bool neg = false;
            if (i < e && (b[i] == (byte)'+' || b[i] == (byte)'-')) { neg = b[i] == (byte)'-'; i++; }
            long mant = 0;
            int sig = 0, frac = 0, digits = 0;
            bool overflowDigits = false;
            while (i < e && b[i] >= (byte)'0' && b[i] <= (byte)'9')
            {
                digits++;
                if (mant != 0 || b[i] != (byte)'0') { sig++; }
                if (sig <= 15) { mant = mant * 10 + (b[i] - (byte)'0'); } else { overflowDigits = true; }
                i++;
            }
            if (i < e && b[i] == (byte)'.')
            {
                i++;
                while (i < e && b[i] >= (byte)'0' && b[i] <= (byte)'9')
                {
                    digits++;
                    if (mant != 0 || b[i] != (byte)'0') { sig++; }
                    if (sig <= 15) { mant = mant * 10 + (b[i] - (byte)'0'); frac++; } else { overflowDigits = true; }
                    i++;
                }
            }
            if (digits == 0) { return ClassifyWord(b, s, e); }
            bool hasExp = false;
            if (i < e && (b[i] == (byte)'e' || b[i] == (byte)'E'))
            {
                hasExp = true;
                i++;
                if (i < e && (b[i] == (byte)'+' || b[i] == (byte)'-')) { i++; }
                int ed = 0;
                while (i < e && b[i] >= (byte)'0' && b[i] <= (byte)'9') { ed++; i++; }
                if (ed == 0) { return ClassifyWord(b, s, e); }
            }
            if (i != e) { return ClassifyWord(b, s, e); }
            if (!hasExp && !overflowDigits && frac < Pow10.Length)
            {
                // Both operands exact (mant < 2^53, 10^frac exact for frac <= 22):
                // IEEE division gives the correctly rounded value.
                value = mant / Pow10[frac];
                if (neg) { value = -value; }
                return TokOk;
            }
            string t = System.Text.Encoding.ASCII.GetString(b, s, e - s);
            double v;
            // .NET Framework returns false on overflow, .NET Core returns +/-Infinity.
            if (!double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out v)) { return TokNonfinite; }
            if (double.IsInfinity(v) || double.IsNaN(v)) { return TokNonfinite; }
            value = v;
            return TokOk;
        }

        private static readonly string[] NonfiniteWords = new string[] {
            "nan", "inf", "infinity", "1.#ind", "1.#qnan", "1.#snan", "1.#inf", "snan", "qnan"
        };

        private static int ClassifyWord(byte[] b, int s, int e)
        {
            int a = s;
            if (a < e && (b[a] == (byte)'+' || b[a] == (byte)'-')) { a++; }
            // UTF-8 infinity sign U+221E (E2 88 9E) anywhere in the token
            for (int i = a; i + 2 < e; i++)
            {
                if (b[i] == 0xE2 && b[i + 1] == 0x88 && b[i + 2] == 0x9E) { return TokNonfinite; }
            }
            int len = e - a;
            if (len <= 0 || len > 16) { return TokMalformed; }
            char[] c = new char[len];
            for (int i = 0; i < len; i++)
            {
                byte ch = b[a + i];
                if (ch >= 128) { return TokMalformed; }
                c[i] = char.ToLowerInvariant((char)ch);
            }
            string w = new string(c);
            if (w.StartsWith("nan(", StringComparison.Ordinal)) { return TokNonfinite; }
            for (int i = 0; i < NonfiniteWords.Length; i++) { if (w == NonfiniteWords[i]) { return TokNonfinite; } }
            return TokMalformed;
        }

        private static string ToHex(byte[] h)
        {
            char[] c = new char[h.Length * 2];
            const string hex = "0123456789abcdef";
            for (int i = 0; i < h.Length; i++) { c[2 * i] = hex[h[i] >> 4]; c[2 * i + 1] = hex[h[i] & 15]; }
            return new string(c);
        }
    }
}
