package net.loss;

import datastruct.Matrix;

public class CategoricalCrossEntropyLoss implements LossFunction {

    private static double eps = 1e-12;
    private int padId;

    public CategoricalCrossEntropyLoss(int padId) {
        this.padId = padId;
    }

    @Override
    public double calcLoss(Matrix predicted, Matrix actual) {
        int T = predicted.getRowDim();
        int V = predicted.getColDim();

        boolean isSparse = (actual.getColDim() == 1);
        double lossSum = 0.0;

        int count = 0;

        for(int t=0;t<T;t++) {
            if(isSparse) {
                int y = (int) Math.round(actual.get(t, 0));

                if(y == padId) continue;

                assert (y > 0 && y < V);

                double p = clamp(predicted.get(t, y), eps, 1.0);
                lossSum += -Math.log(p);
                count++;
            } else {
                // one-hot labled

                double rowLoss = 0.0;
                boolean anyPositive = false;
                for(int j=0;j<V;j++) {
                    double y = actual.get(t, j);
                    if(y > 0.0) anyPositive = true;
                    double p = clamp(predicted.get(t, j), eps, 1.0);
                    rowLoss += -y * Math.log(p);
                }
                if(anyPositive) {
                    // skip zero-rows

                    lossSum += rowLoss;
                    count++;
                }
            }
        }

        return (count == 0) ? 0.0 : lossSum / count;
    }

    @Override
    public Matrix calcDerivative(Matrix predicted, Matrix actual) {
        int T = predicted.getRowDim();
        int V = predicted.getColDim();

        boolean isSparse = (actual.getColDim() == 1);

        Matrix dP = new Matrix(T, V);
        int count = 0;

        if(isSparse) {
            // dP[t, j] = (P[t, j] - 1_{j=y_t}) / N
            for (int t=0;t<T;t++) {
                int y = (int) Math.round(actual.get(t, 0));
                if(y == padId) {
                    // skip incorrect labels

                    for(int j=0;j<V;j++) dP.set(t, j, 0.0);
                    continue;
                }
                for(int j=0;j<V;j++) {
                    double grad = predicted.get(t, j) - ((j == y) ? 1.0 : 0.0);
                    dP.set(t, j, grad);
                }
                count++;
            }
        } else {
            // dP = (P - Y) / N
            for(int t=0;t<T;t++) {
                boolean anyPositive = false;
                for(int j=0;j<V;j++) {
                    double y = actual.get(t, j);
                    if(y > 0.0) anyPositive = true;

                    double grad = predicted.get(t, j) - y;
                    dP.set(t, j, grad);
                }
                if(anyPositive) count++;
            }
        }

        if(count > 0) dP = dP.mulScalar(1.0 / count);
        return dP;
    }

    private double clamp(double x, double lo, double hi) {
        return (x < lo) ? lo : Math.min(x, hi);
    }
}
