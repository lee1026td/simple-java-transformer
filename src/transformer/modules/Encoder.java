package transformer.modules;

import datastruct.Matrix;
import net.normalizer.Normalizer;
import net.optimizer.Optimizer;

import java.util.function.Supplier;

public class Encoder {

    private Normalizer normalizer;
    private EncoderBlock[] encoderBlocks;

    public Encoder(int dModel,
                   int dFF,
                   int h,
                   double attnDropoutRate,
                   double dropoutRate,
                   Optimizer optimizer,
                   boolean useBias,
                   int encoderBlockNum,
                   Supplier<Normalizer> normalizer,
                   Supplier<Normalizer> blockNorm1,
                   Supplier<Normalizer> blockNorm2) {
        this.normalizer = normalizer.get();
        encoderBlocks = new EncoderBlock[encoderBlockNum];

        for(int i=0;i<encoderBlockNum;i++) {
            encoderBlocks[i] = new EncoderBlock(
                new MultiHeadAttentionBlock(dModel, h, attnDropoutRate, dropoutRate, optimizer, useBias),
                    new FeedForwardBlock(dModel, dFF, dropoutRate, optimizer),
                    blockNorm1.get(),
                    blockNorm2.get(),
                    dropoutRate
            );
        }
    }

    public Encoder(int dModel,
                   int dFF,
                   int h,
                   double attnDropoutRate,
                   double dropoutRate,
                   Optimizer optimizer,
                   boolean useBias,
                   int encoderBlockNum,
                   Supplier<Normalizer> normalizer) {
        this(dModel, dFF, h, attnDropoutRate, dropoutRate, optimizer, useBias, encoderBlockNum, normalizer, normalizer, normalizer);
    }

    public Matrix forward(Matrix X, Matrix sourceMask, boolean training) {
        Matrix res = X;

        for(EncoderBlock layer : encoderBlocks) {
            res = layer.forward(res, sourceMask, training);
        }

        return normalizer.forward(res);
    }

    public Matrix backward(Matrix dY) {
        Matrix dRes = normalizer.backward(dY);

        for(int i=encoderBlocks.length-1;i>=0;i--) {
            dRes = encoderBlocks[i].backward(dRes);
        }

        return dRes;
    }

    public void update() {
        for(EncoderBlock layer : encoderBlocks) layer.update();
        normalizer.update();
    }
}
