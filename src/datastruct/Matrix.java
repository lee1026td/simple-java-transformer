package datastruct;

import java.util.Arrays;

public class Matrix {
    private double[][] elements;
    private int rowDim;
    private int colDim;

    public Matrix(int rowDim, int colDim) {
        this.rowDim = rowDim;
        this.colDim = colDim;
        elements = new double[rowDim][colDim];
    }

    public Matrix(double[][] elements) {
        this.elements = elements;
        rowDim = elements.length;
        colDim = elements[0].length;
    }

    public Matrix addMat(Matrix mat) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = elements[i][j] + mat.elements[i][j];
            }
        }

        return res;
    }

    public Matrix subMat(Matrix mat) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = elements[i][j] - mat.elements[i][j];
            }
        }

        return res;
    }

    public Matrix addScalar(double scalar) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = elements[i][j] + scalar;
            }
        }

        return res;
    }

    public Matrix addRowVec(Matrix vector) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            res.setRow(i, res.getRow(i).addMat(vector));
        }

        return res;
    }

    public Matrix subScalar(double scalar) {
        return addScalar(-scalar);
    }

    public void addInPlace(Matrix mat) {
        subInPlace(mat.mulScalar(-1));
    }

    public void subInPlace(Matrix mat) {
        for (int i=0;i<rowDim;i++) {
            for (int j=0;j<colDim;j++) {
                this.elements[i][j] -= mat.getArray()[i][j];
            }
        }
    }

    public Matrix mulMat(Matrix mat) {
        Matrix res = new Matrix(rowDim, mat.colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<mat.colDim;j++) {
                for(int k=0;k<colDim;k++) {
                    res.elements[i][j] += elements[i][k] * mat.elements[k][j];
                }
            }
        }

        return res;
    }

    public Matrix mulScalar(double scalar) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = elements[i][j] * scalar;
            }
        }

        return res;
    }

    public Matrix mulHadamard(Matrix mat) {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = elements[i][j] * mat.elements[i][j];
            }
        }

        return res;
    }

    public Matrix divHadamard(Matrix mat) {
        Matrix res = new Matrix(this.rowDim, this.colDim);
        for (int i = 0; i < rowDim; i++) {
            for (int j = 0; j < colDim; j++) {
                double denom = mat.getArray()[i][j];
                double numer = elements[i][j];

                if (Double.isNaN(denom) || denom == 0.0 || Double.isInfinite(denom)) {
                    res.elements[i][j] = 0.0;
                } else {
                    res.elements[i][j] = numer / denom;
                }
            }
        }
        return res;
    }

    public Matrix sqrt() {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = Math.sqrt(elements[i][j]);
            }
        }
        return res;
    }

    public Matrix inverseElements() {
        Matrix res = new Matrix(rowDim, colDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[i][j] = 1.0 / res.elements[i][j];
            }
        }

        return res;
    }

    public Matrix transpose() {
        Matrix res = new Matrix(colDim, rowDim);

        for(int i=0;i<rowDim;i++) {
            for(int j=0;j<colDim;j++) {
                res.elements[j][i] = elements[i][j];
            }
        }

        return res;
    }

    public double sum() {
        assert this.colDim == 1;

        double sum = 0.0;
        for(int i=0;i<rowDim;i++) {
            sum += elements[i][0];
        }

        return sum;
    }

    public double getRowMax(int row) {
        double max = Double.MIN_VALUE;
        for(double d : elements[row]) {
            if(d > max) max = d;
        }

        return max;
    }

    public double getColMax(int col) {
        double max = Double.MIN_VALUE;
        Matrix tranposed = this.transpose();

        for(double d : tranposed.elements[col]) {
            if(d > max) max = d;
        }

        return max;
    }

    public Matrix getColumnTo(int startCol, int endCol) {
        int ncol = endCol - startCol + 1;

        double[][] res = new double[rowDim][ncol];

        if(ncol <= colDim) {

            for(int i=0;i<rowDim;i++) {
                int index = 0;
                for(int j=startCol;j<=endCol;j++) {
                    res[i][index++] = elements[i][j];
                }
            }
            return new Matrix(res);
        } else {
            return null;
        }
    }

    public Matrix padCol(int colSize) {
        double[][] padded = new double[this.rowDim][colSize];
        for (int i = 0; i < this.rowDim; i++) {
            double b = this.getArray()[i][0];
            for (int j = 0; j < colSize; j++) {
                padded[i][j] = b;
            }
        }
        return new Matrix(padded);
    }

    public Matrix sumCols() {
        double[][] result = new double[rowDim][1];

        for(int i = 0; i < rowDim; i++) {
            double sum = 0;
            for(int j = 0; j < colDim; j++) {
                sum += elements[i][j];
            }
            result[i][0] = sum;
        }

        return new Matrix(result);
    }

    public double[][] getArray() {
        return elements;
    }

    public double get(int row, int col) {
        return elements[row][col];
    }

    public int getRowDim() {
        return rowDim;
    }

    public int getColDim() {
        return colDim;
    }

    public void printMatrix() {
        for(double[] arr : elements) {
            for(double d : arr) {
                System.out.print(d + ", ");
            }
            System.out.println();
        }
    }

    public void set(int row, int col, double val) {
        elements[row][col] = val;
    }

    public void fill(double val) {
        for(double[] row : elements) {
            Arrays.fill(row, val);
        }
    }

    public void setRow(int row, double[] vector) {
        elements[row] = vector;
    }

    public void setRow(int row, Matrix vector) {
        elements[row] = vector.getArray()[0];
    }

    public Matrix getRow(int row) {
        double[][] rowArr = { elements[row] };
        return new Matrix(rowArr);
    }

    public Matrix sliceRows(int rows) {
        Matrix res = new Matrix(rows, colDim);

        for(int i=0;i<rows;i++) {
            res.setRow(i, elements[i]);
        }

        return res;
    }

    public Matrix sliceCols(int from, int to) {
        assert (0 <= from && colDim >= to && from <= to);
        int nColDim = to - from;

        Matrix res = new Matrix(rowDim, nColDim);
        for(int i=0;i<rowDim;i++) {
            double[] nrow = Arrays.copyOfRange(elements[i], from, to);
            res.setRow(i, nrow);
        }

        return res;
    }

    public double getRowMean(int row) {
        double mean = 0.0;

        for(int i=0;i<colDim;i++) {
            mean += elements[row][i];
        }

        mean /= colDim;

        return mean;
    }

    public double getRowVariance(int row) {
        double var = 0.0;
        double mean = getRowMean(row);

        for(int i=0;i<colDim;i++) {
            double xc = elements[row][i] - mean;
            var += xc * xc;
        }

        var /= colDim;

        return var;
    }

    public String shape() {
        return "[" + rowDim + ", " + colDim + "]";
    }
}
