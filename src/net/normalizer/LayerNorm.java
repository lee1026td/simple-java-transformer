package net.normalizer;

import datastruct.Matrix;
import net.initializer.Initializer;
import net.optimizer.Optimizer;

public class LayerNorm implements Normalizer {

    private int dModel;
    private double eps;
    private boolean affine;

    private Matrix gamma;
    private Matrix beta;

    private Matrix dGamma;
    private Matrix dBeta;

    private Matrix xHat;
    private double[] mean;
    private double[] invStd;

    private Optimizer optimizer;


    public LayerNorm(int dModel, double eps, Optimizer optimizer, boolean affine) {
        this.dModel = dModel;
        this.eps = eps;
        this.optimizer = optimizer;
        this.affine = affine;

        this.gamma = new Matrix(1, dModel);
        this.beta = new Matrix(1, dModel);
        dGamma = new Matrix(1, dModel);
        dBeta = new Matrix(1, dModel);

        if(affine) gamma.fill(1.0);
    }

    @Override
    public Matrix forward(Matrix X) {
        // X : (seqLen, dModel)

        int seqLen = X.getRowDim();
        Matrix Y = new Matrix(seqLen, dModel);

        xHat = new Matrix(seqLen, dModel);
        mean = new double[seqLen];
        invStd = new double[seqLen];

        for(int i=0;i<seqLen;i++) {
            mean[i] = X.getRowMean(i);
            invStd[i] = 1.0 / Math.sqrt(X.getRowVariance(i) + eps);

            for(int j=0;j<dModel;j++) {
                double hat = (X.get(i, j) - mean[i]) * invStd[i];
                xHat.set(i, j, hat);

                double res = hat * gamma.get(0, j) + beta.get(0, j);
                Y.set(i, j, res);
            }
        }

        return Y;
    }

    @Override
    public Matrix backward(Matrix dY) {
        int seqLen = dY.getRowDim();
        Matrix dX = new Matrix(seqLen, dModel);

        dGamma.fill(0.0);
        dBeta.fill(0.0);

        if(affine) {
            // dGamma, dBeta
            for (int j = 0; j < dModel; j++) {
                double dg = 0.0, db = 0.0;

                for (int i = 0; i < seqLen; i++) {
                    double dy = dY.get(i, j);
                    db += dy;
                    dg += dy * xHat.get(i, j);
                }

                dGamma.set(0, j, dg);
                dBeta.set(0, j, db);
            }
        }

        // dX
        for(int i=0;i<seqLen;i++) {
            double inv = invStd[i];

            // s1 = sum_j(dY * gamma)
            // s2 = sum_j(dY * gamma * xHat)
            double s1 = 0.0, s2 = 0.0;
            for(int j=0;j<dModel;j++) {
                double g = dY.get(i, j) * gamma.get(0, j);
                s1 += g;
                s2 += g * xHat.get(i, j);
            }

            // dX_{i,j} = inv/dModel * (dModel * g_{i,j} - s1 - xHat_{i,j} * s2)
            for(int j=0;j<dModel;j++) {
                double g = dY.get(i, j) * gamma.get(0, j);
                double dx = (inv / dModel) * (dModel * g - s1 - xHat.get(i, j) * s2);
                dX.set(i, j, dx);
            }
        }

        return dX;
    }

    @Override
    public void update() {
        // param update
        if(!affine) return;
        optimizer.update(gamma, dGamma, beta, dBeta);
        dGamma.fill(0.0);
        dBeta.fill(0.0);
    }

    @Override
    public Matrix getGamma() {
        return gamma;
    }

    @Override
    public Matrix getBeta() {
        return beta;
    }
}
