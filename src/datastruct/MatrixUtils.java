package datastruct;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.IntStream;

public final class MatrixUtils {

    public static Matrix concatCols(Matrix[] matrices) {
        int rowDim = matrices[0].getRowDim();

        int[] colDims = Arrays.stream(matrices).mapToInt(Matrix::getColDim).toArray();
        int totalCols = Arrays.stream(colDims).sum();

        Matrix res = new Matrix(rowDim, totalCols);

        int[] offsets = new int[colDims.length];
        Arrays.parallelPrefix(colDims, Integer::sum);
        for(int i=1;i<offsets.length;i++) offsets[i] = colDims[i-1];

        IntStream.range(0, rowDim).forEach(r -> {
            double[] dst = res.getRow(r).getArray()[0];
            AtomicInteger ai = new AtomicInteger(0);
            Arrays.stream(matrices).forEach(m -> {
                int idx = ai.getAndIncrement();
                double[] src = m.getRow(r).getArray()[0];
                System.arraycopy(src, 0, dst, offsets[idx], src.length);
            });
            res.setRow(r, dst);
        });

        return res;
    }

    public static Matrix[] splitColsEqual(Matrix M, int parts) {
        int d = M.getColDim();

        int dk = d / parts;

        return IntStream.range(0, parts).mapToObj(h -> M.sliceCols(h * dk, (h + 1) * dk))
                .toArray(Matrix[]::new);
    }

    public static Matrix[] splitColsByWidths(Matrix M, int... widths) {
        AtomicInteger start = new AtomicInteger(0);

        return Arrays.stream(widths).mapToObj(w -> {
            int s = start.getAndAdd(w);
            return M.sliceCols(s, s + w);
        }).toArray(Matrix[]::new);
    }

    public static void addSlice(Matrix dst, Matrix src, int c0, int c1) {
        int r = dst.getRowDim();
        int width = c1 - c0;

        double[][] D = dst.getArray();
        double[][] S = src.getArray();

        for(int i=0;i<r;i++) {
            double[] dRow = D[i];
            double[] sRow = S[i];

            for(int j=0;j<width;j++) {
                dRow[c0 + j] += sRow[j];
            }
        }
    }

    public static Matrix rowSum(Matrix X) {
        int rowDim = X.getRowDim(), colDim = X.getColDim();
        Matrix res = new Matrix(1, colDim);
        for(int j=0;j<colDim;j++) {
            double s = 0.0;
            for(int i=0;i<rowDim;i++) {
                s += X.get(i, j);
            }

            res.set(0, j, s);
        }
        return res;
    }
}
