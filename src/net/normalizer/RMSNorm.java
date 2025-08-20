package net.normalizer;

import datastruct.Matrix;
import net.initializer.Initializer;
import net.optimizer.Optimizer;

public class RMSNorm implements Normalizer {

    private int dModel;
    private double eps;
    private Matrix gamma;       // (1, dModel)
    private Matrix dGamma;      // (1, dModel)

    private Matrix xHat;        // (seqLen, dModel)
    private double[] rms;       // (seqLen)

    private Optimizer optimizer;

    public RMSNorm(int dModel, double eps, Optimizer optimizer) {
        this.dModel = dModel;
        this.eps = eps;
        this.optimizer = optimizer;

        gamma = Initializer.fill(1, dModel, 1.0);
        dGamma = new Matrix(1, dModel);
    }

    @Override
    public Matrix forward(Matrix X) {
        int seqLen = X.getRowDim();
        Matrix Y = new Matrix(seqLen, dModel);

        xHat = new Matrix(seqLen, dModel);
        rms = new double[seqLen];

        Matrix squared = X.mulHadamard(X);

        for(int i=0;i<seqLen;i++) {
            double meanSq = squared.getRowMean(i);
            double r = Math.sqrt(meanSq + eps);
            rms[i] = r;

            for(int j=0;j<dModel;j++) {
                double hat = X.get(i, j) / r;

                xHat.set(i, j, hat);
                Y.set(i, j, hat * gamma.get(0, j));
            }
        }
        return Y;
    }

    @Override
    public Matrix backward(Matrix dY) {
        int seqLen = dY.getRowDim();
        Matrix dX = new Matrix(seqLen, dModel);

        dGamma.fill(0.0);

        // dGamma
        for(int j=0;j<dModel;j++) {
            double dg = 0.0;
            for(int i=0;i<seqLen;i++) {
                dg += dY.get(i, j) * xHat.get(i, j);
            }
            dGamma.set(0, j, dg);
        }

        // dX
        for(int i=0;i<seqLen;i++) {
            double r = rms[i];

            // m_i = (1/dModel) * sum_j (dY_{i,j} * gamma_j * xHat_{i,j})
            double mi = 0.0;
            for(int j=0;j<dModel;j++) {
                mi += dY.get(i, j) * gamma.get(0, j) * xHat.get(i, j);
            }
            mi /= dModel;

            for(int j=0;j<dModel;j++) {
                double dy = dY.get(i, j);
                double g = gamma.get(0, j);
                double dx = (g / r) * (dy - xHat.get(i, j) * mi);
                dX.set(i, j, dx);
            }
        }

        return dX;
    }

    @Override
    public void update() {
        optimizer.update(gamma, dGamma, null, null);
        dGamma.fill(0.0);
    }

    @Override
    public Matrix getGamma() {
        return gamma;
    }

    @Override
    public Matrix getBeta() {
        return null;
    }
}
