package net;

import datastruct.Matrix;
import net.activation.ActivationFunc;
import net.initializer.Initializer;

public class Layer {

    private Matrix W;
    private Matrix B;
    private Matrix X;
    private Matrix Z;
    private Matrix out;

    private Matrix dZ;
    private Matrix dW;
    private Matrix dB;

    private ActivationFunc func;
    private double dropoutRate;
    private Dropout dropoutMask;

    public Layer(int inputDim, int outputDim, ActivationFunc func, Initializer.InitType initType) {
        this(inputDim, outputDim, func, initType, 0.0);
    }

    public Layer(int inputDim, int outputDim, ActivationFunc func, Initializer.InitType initType, double dropoutRate) {
        this.W = Initializer.init(outputDim, inputDim, initType);
        this.B = Initializer.init(outputDim, 1, Initializer.InitType.NORMAL);
        this.func = func;
        this.dropoutRate = dropoutRate;
        dropoutMask = new Dropout(dropoutRate);
    }

    public Matrix forward(Matrix X, boolean training) {
        this.X = X;
        Z = W.mulMat(X);

        int colSize = Z.getColDim();
        Z = Z.addMat(B.padCol(colSize));

        out = func.calcActivationResult(Z);     // A = f(Z)

        out = dropoutMask.forward(out, training);

        return out;
    }

    public Matrix forward(Matrix X) {
        return forward(X, true);
    }

    public Matrix backward(Matrix delta) {

        Matrix dA = dropoutMask.backward(delta);

        dZ = dA.mulHadamard(func.calcDerivationResult(Z));


        dW = dZ.mulMat(X.transpose()).mulScalar((double) 1 / X.getColDim());
        dB = dZ.sumCols().mulScalar((double) 1 / X.getColDim());

        if (dropoutMask != null) dropoutMask.clear();

        return W.transpose().mulMat(dZ);
    }

    public Matrix getWeights() { return W; }
    public Matrix getBias() { return B; }
    public Matrix getWeightGradient() { return dW; }
    public Matrix getBiasGradient() { return dB; }
    public Matrix getZ() { return Z; }

    public void setWeights(Matrix W) {
        this.W = W;
    }

    public void setBias(Matrix B) {
        this.B = B;
    }

    public Matrix getRes() {
        return out;
    }
}
