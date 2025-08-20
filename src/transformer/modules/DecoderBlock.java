package transformer.modules;

import datastruct.Matrix;
import net.Dropout;
import net.normalizer.Normalizer;

public class DecoderBlock {

    private MultiHeadAttentionBlock selfAttentionBlock;
    private MultiHeadAttentionBlock crossAttentionBlock;
    private FeedForwardBlock ffBlock;
    private Normalizer norm1;
    private Normalizer norm2;
    private Normalizer norm3;

    private Dropout ffnOutDropout;

    private Matrix Y1, Y2, Y3;

    public DecoderBlock(MultiHeadAttentionBlock selfAttentionBlock,
                        MultiHeadAttentionBlock crossAttentionBlock,
                        FeedForwardBlock ffBlock,
                        Normalizer norm1,
                        Normalizer norm2,
                        Normalizer norm3,
                        double dropoutRate) {
        this.selfAttentionBlock = selfAttentionBlock;
        this.crossAttentionBlock = crossAttentionBlock;
        this.ffBlock = ffBlock;
        this.norm1 = norm1;
        this.norm2 = norm2;
        this.norm3 = norm3;
        ffnOutDropout = new Dropout(dropoutRate);
    }

    public DecoderBlock(MultiHeadAttentionBlock selfAttentionBlock,
                        MultiHeadAttentionBlock crossAttentionBlock,
                        FeedForwardBlock ffBlock,
                        Normalizer normalizer,
                        double dropoutRate) {
        this(selfAttentionBlock, crossAttentionBlock, ffBlock, normalizer, normalizer, normalizer, dropoutRate);
    }

    public Matrix forward(Matrix X, Matrix encoderOut, Matrix sourceMask, Matrix targetMask, boolean training) {

        // Pre-LN
        Matrix N1 = norm1.forward(X);
        // Self-Attention
        Matrix selfAttn = selfAttentionBlock.forward(N1, targetMask, training);
        // Residual Connection
        Y1 = X.addMat(selfAttn);

        // Pre-LN
        Matrix N2 = norm2.forward(Y1);
        // Cross-Attention
        Matrix crossAttn = crossAttentionBlock.forwardCross(N2, encoderOut, sourceMask, training);
        // Residual Connection
        Y2 = Y1.addMat(crossAttn);

        // Pre-LN
        Matrix N3 = norm3.forward(Y2);

        // Feed-Forward Network
        Matrix FFN = ffBlock.forward(N3.transpose(), training);
        // Feed-Forward Dropout
        FFN = ffnOutDropout.forward(FFN, training);
        // Residual Connection
        Y3 = Y2.addMat(FFN.transpose());

        return Y3;
    }

    public Grad2 backward(Matrix dY3) {
        // Feed-Forward Network + Dropout Backpropagation
        Matrix dFFN = ffnOutDropout.backward(dY3.transpose());
        dFFN = ffBlock.backward(dFFN);
        dFFN = norm3.backward(dFFN.transpose());
        Matrix dY2 = dY3.addMat(dFFN);

        // Cross-Attention Gradients = (dQ, dKV)
        MultiHeadAttentionBlock.Grad2 dCrossAttn = crossAttentionBlock.backwardCross(dY2);

        // dQ -> Backpropated to previous decoder layer
        Matrix dN2 = dCrossAttn.getdXQ();
        // dEncOut (dKV) -> Sum of all dEncOut of each DecoderBlock is backpropagated to last hidden EncoderBlock
        Matrix dEncOut = dCrossAttn.getdXKV();
        dN2 = norm2.backward(dN2);
        Matrix dY1 = dY2.addMat(dN2);

        // Self-Attention Gradients
        Matrix dSelfAttn = selfAttentionBlock.backward(dY1);
        Matrix dN1 = norm1.backward(dSelfAttn);
        Matrix dX = dY1.addMat(dN1);

        return new Grad2(dX, dEncOut);
    }

    public void update() {
        crossAttentionBlock.update();
        selfAttentionBlock.update();
        ffBlock.update();
        norm1.update(); norm2.update(); norm3.update();
    }

    public static final class Grad2 {
        public final Matrix dX;
        public final Matrix dEncOut;

        public Grad2(Matrix dX, Matrix dEncOut) { this.dX = dX; this.dEncOut = dEncOut; }
    }


}
