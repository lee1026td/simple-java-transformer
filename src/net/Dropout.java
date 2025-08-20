package net;

import datastruct.Matrix;
import net.initializer.Initializer;

public class Dropout {

    private double dropoutRate;
    private double keep;
    private Matrix lastMask;

    public Dropout(double dropoutRate) {
        this.dropoutRate = dropoutRate;
        keep = 1.0 - dropoutRate;
    }

    public Matrix forward(Matrix M, boolean training) {
        if(!training || dropoutRate == 0.0) { lastMask = null; return M; }
        lastMask = Initializer.randomBernoulli(M.getRowDim(), M.getColDim(), 1.0 - dropoutRate);
        return M.mulHadamard(lastMask).mulScalar(1.0 / keep);
    }

    public Matrix backward(Matrix dY) {
        if(lastMask == null || dropoutRate == 0.0) return dY;
        return dY.mulHadamard(lastMask).mulScalar(1.0 / keep);
    }

    public void clear() { lastMask = null; }
}
