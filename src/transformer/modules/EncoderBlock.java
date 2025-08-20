package transformer.modules;

import datastruct.Matrix;
import net.Dropout;
import net.normalizer.Normalizer;

public class EncoderBlock {

    private MultiHeadAttentionBlock selfAttentionBlock;
    private FeedForwardBlock ffBlock;
    private Normalizer norm1;
    private Normalizer norm2;

    private final Dropout ffnOutDropout;

    private Matrix Y1, Y2;

    public EncoderBlock(MultiHeadAttentionBlock selfAttentionBlock,
                        FeedForwardBlock ffBlock,
                        Normalizer norm1,
                        Normalizer norm2,
                        double dropoutRate) {
        this.selfAttentionBlock = selfAttentionBlock;
        this.ffBlock = ffBlock;
        this.norm1 = norm1;
        this.norm2 = norm2;
        ffnOutDropout = new Dropout(dropoutRate);
    }

    public EncoderBlock(MultiHeadAttentionBlock selfAttentionBlock,
                        FeedForwardBlock ffBlock,
                        Normalizer normalizer,
                        double dropoutRate) {
        this(selfAttentionBlock, ffBlock, normalizer, normalizer, dropoutRate);
    }

    public Matrix forward(Matrix X, Matrix sourceMask, boolean training) {
        Matrix N1 = norm1.forward(X);
        Matrix Attn = selfAttentionBlock.forward(N1, sourceMask, training);

        Y1 = X.addMat(Attn);

        Matrix N2 = norm2.forward(Y1);

        Matrix FFN = ffBlock.forward(N2.transpose(), training);

        FFN = ffnOutDropout.forward(FFN, training);

        Y2 = Y1.addMat(FFN.transpose());

        return Y2;
    }

    public Matrix backward(Matrix dY2) {
        Matrix dFFN = ffnOutDropout.backward(dY2.transpose());
        dFFN = ffBlock.backward(dFFN);
        dFFN = norm2.backward(dFFN.transpose());

        Matrix dY1 = dY2.addMat(dFFN);

        Matrix dAttn = selfAttentionBlock.backward(dY1);
        dAttn = norm1.backward(dAttn);

        Matrix dX = dY1.addMat(dAttn);

        return dX;
    }

    public void update() {
        selfAttentionBlock.update();
        ffBlock.update();
        norm1.update();
        norm2.update();
    }
}
