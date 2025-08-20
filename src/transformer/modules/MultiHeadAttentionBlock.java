package transformer.modules;

import datastruct.Matrix;
import datastruct.MatrixUtils;
import net.Dropout;
import net.activation.Softmax;
import net.initializer.Initializer;
import net.optimizer.Optimizer;

import java.util.Arrays;

public class MultiHeadAttentionBlock {

    private int dModel;
    private int h;
    private double attnDropoutRate;
    private double dropoutRate;
    private boolean useBias;

    private int d_k;            // dModel / h

    /* (dModel, dModel) */
    private Matrix WQ, dWQ;
    private Matrix WK, dWK;
    private Matrix WV, dWV;
    private Matrix WO, dWO;

    private Matrix bQ, dbQ;
    private Matrix bK, dbK;
    private Matrix bV, dbV;
    private Matrix bO, dbO;

    private Matrix Xq, Xkv, Q, K, V, O, Y;
    private Matrix[] P_heads;

    private Dropout[] attnDropMasks;
    private Dropout outDropMask;

    private Softmax softmax;
    private Optimizer optimizer;

    public MultiHeadAttentionBlock(int dModel,
                                   int h,
                                   double attnDropoutRate,
                                   double dropoutRate,
                                   Optimizer optimizer,
                                   boolean useBias) {
        this.dModel = dModel;
        this.h = h;
        this.attnDropoutRate = attnDropoutRate;
        this.dropoutRate = dropoutRate;
        this.useBias = useBias;
        this.optimizer = optimizer;

        softmax = new Softmax();

        assert dModel % h == 0 : "dModel is not divisible by h";

        d_k = dModel / h;
        WQ = Initializer.init(dModel, dModel, Initializer.InitType.XAVIER);
        WK = Initializer.init(dModel, dModel, Initializer.InitType.XAVIER);
        WV = Initializer.init(dModel, dModel, Initializer.InitType.XAVIER);
        WO = Initializer.init(dModel, dModel, Initializer.InitType.XAVIER);

        dWQ = new Matrix(dModel, dModel);
        dWK = new Matrix(dModel, dModel);
        dWV = new Matrix(dModel, dModel);
        dWO = new Matrix(dModel, dModel);

        if(useBias) {
            bQ = Initializer.fill(1, dModel, 0.0);
            bK = Initializer.fill(1, dModel, 0.0);
            bV = Initializer.fill(1, dModel, 0.0);
            bO = Initializer.fill(1, dModel, 0.0);

            dbQ = new Matrix(1, dModel);
            dbK = new Matrix(1, dModel);
            dbV = new Matrix(1, dModel);
            dbO = new Matrix(1, dModel);
        }

        outDropMask = (dropoutRate > 0.0) ? new Dropout(dropoutRate) : null;

        if(attnDropoutRate > 0.0) {
            attnDropMasks = new Dropout[h];
            Arrays.setAll(attnDropMasks, i -> new Dropout(attnDropoutRate));
        } else {
            attnDropMasks = null;
        }

    }

    public Matrix forward(Matrix X, Matrix mask, boolean training) {
        return forwardCross(X, X, mask, training);
    }

    public Matrix forwardCross(Matrix Xq, Matrix Xkv, Matrix mask, boolean training) {

        this.Xq = Xq;         // (seqLen, dModel)
        this.Xkv = Xkv;

        /* (seqLen, dModel) */
        Q = Xq.mulMat(WQ);
        K = Xkv.mulMat(WK);
        V = Xkv.mulMat(WV);

        if(useBias) {
            Q = Q.addRowVec(bQ);
            K = K.addRowVec(bK);
            V = V.addRowVec(bV);
        }

        Matrix[] O_heads = new Matrix[h];
        P_heads = new Matrix[h];

        double scale = 1.0 / Math.sqrt(d_k);

        for(int i=0;i<h;i++) {
            int i0 = i * d_k, i1 = i0 + d_k;

            /* (seqLen, d_k) */
            Matrix hQ = Q.sliceCols(i0, i1);
            Matrix hK = K.sliceCols(i0, i1);
            Matrix hV = V.sliceCols(i0, i1);

            // score = QK^T/sqrt(d_k)
            // (seqLen, seqLen)
            Matrix AttnScores = hQ.mulMat(hK.transpose()).mulScalar(scale);

            // add mask
            if(mask != null) {
                AttnScores.addInPlace(mask);
            }

            Matrix Attn = softmax.calcActivationResult(AttnScores);

            if(attnDropMasks != null) Attn = attnDropMasks[i].forward(Attn, training);

            P_heads[i] = Attn;

            // (seqLen, d_k)
            Matrix hO = Attn.mulMat(hV);

            O_heads[i] = hO;

        }

        // (seqLen, dModel)
        O = MatrixUtils.concatCols(O_heads);

        // (seqLen, dModel)
        Y = O.mulMat(WO);

        if(useBias) Y = Y.addRowVec(bO);

        if(outDropMask != null) Y = outDropMask.forward(Y, training);

        return Y;
    }

    public Matrix backward(Matrix dY) {
        Grad2 g = backwardCross(dY);
        return g.dXQ.addMat(g.dXKV);
    }

    public Grad2 backwardCross(Matrix dY) {
        int Tq = dY.getRowDim();
        int Tk = Xkv.getRowDim();

        if(outDropMask != null) dY = outDropMask.backward(dY);

        dWO.addInPlace(O.transpose().mulMat(dY));
        if(useBias) dbO.addInPlace(MatrixUtils.rowSum(dY));

        // (seqLen, dModel)
        Matrix dO = dY.mulMat(WO.transpose());

        // (seqLen, d_k)
        Matrix[] hdO = MatrixUtils.splitColsEqual(dO, h);

        Matrix dQ = new Matrix(Tq, dModel);
        Matrix dK = new Matrix(Tk, dModel);
        Matrix dV = new Matrix(Tk, dModel);

        double invSqrt = 1.0 / Math.sqrt(d_k);

        for(int i=0;i<h;i++) {
            int i0 = i * d_k, i1 = i0 + d_k;

            Matrix hQ = Q.sliceCols(i0, i1), hK = K.sliceCols(i0, i1), hV = V.sliceCols(i0, i1);
            Matrix hP = P_heads[i];
            Matrix hdO_h = hdO[i];

            Matrix hdV = hP.transpose().mulMat(hdO_h);
            Matrix hdP = hdO_h.mulMat(hV.transpose());

            if(attnDropMasks != null) hdP = attnDropMasks[i].backward(hdP);

            Matrix hdScore = softmax.calcDerivationResult(hP, hdP);

            Matrix hdQ = hdScore.mulMat(hK).mulScalar(invSqrt);
            Matrix hdK = hdScore.transpose().mulMat(hQ).mulScalar(invSqrt);

            MatrixUtils.addSlice(dQ, hdQ, i0, i1);
            MatrixUtils.addSlice(dK, hdK, i0, i1);
            MatrixUtils.addSlice(dV, hdV, i0, i1);

            if(attnDropMasks != null && attnDropMasks[i] != null) attnDropMasks[i].clear();
        }

        dWQ.addInPlace(Xq.transpose().mulMat(dQ));
        dWK.addInPlace(Xkv.transpose().mulMat(dK));
        dWV.addInPlace(Xkv.transpose().mulMat(dV));

        if(useBias) {
            dbQ.addInPlace(MatrixUtils.rowSum(dQ));
            dbK.addInPlace(MatrixUtils.rowSum(dK));
            dbV.addInPlace(MatrixUtils.rowSum(dV));
        }

        Matrix dXq = dQ.mulMat(WQ.transpose());
        Matrix dXkv = dK.mulMat(WK.transpose())
                .addMat(dV.mulMat(WV.transpose()));

        if(outDropMask != null) outDropMask.clear();

        return new Grad2(dXq, dXkv);
    }

    public void update() {
        optimizer.update(WQ, dWQ, useBias ? bQ : null, useBias ? dbQ : null);
        optimizer.update(WK, dWK, useBias ? bK : null, useBias ? dbK : null);
        optimizer.update(WV, dWV, useBias ? bV : null, useBias ? dbV : null);
        optimizer.update(WO, dWO, useBias ? bO : null, useBias ? dbO : null);

        dWQ.fill(0.0); dWK.fill(0.0); dWV.fill(0.0); dWO.fill(0.0);
        if(useBias) {
            dbQ.fill(0.0); dbK.fill(0.0); dbV.fill(0.0); dbO.fill(0.0);
        }
    }

    public static final class Grad2 {
        private Matrix dXQ, dXKV;
        public Grad2(Matrix dXQ, Matrix dXKV) { this.dXQ = dXQ; this.dXKV = dXKV; }

        public Matrix getdXQ() { return dXQ; }
        public Matrix getdXKV() { return dXKV; }
    }
}
